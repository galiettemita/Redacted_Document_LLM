from __future__ import annotations

import logging
from contextlib import ExitStack
from time import time
from typing import Literal
from uuid import UUID

import httpx
from pydantic import BaseModel, Field, ValidationError
from redis import Redis
from sqlalchemy.orm import load_only

from redacted_backend.config import Settings
from redacted_backend.db.base import Database
from redacted_backend.db.models import AnalysisJob
from redacted_backend.db.repositories.passages import PassageRepository
from redacted_backend.db.repositories.visible_examples import VisibleExampleRepository, artifact_example
from redacted_backend.domain.analysis import AnalysisStatus, PredictionBasis
from redacted_backend.domain.predictions import PredictionRecord
from redacted_backend.evaluation import EvaluationOutcome, judge_archive_prediction
from redacted_backend.models.openai_gateway import ModelGatewayError, OpenAIHttpTransport
from redacted_backend.models.prediction_judges import JudgeLabel


logger = logging.getLogger(__name__)
_STALLED_AFTER_SECONDS = 900


class EvaluationVote(BaseModel):
    model: str
    label: JudgeLabel


class EvaluationView(BaseModel):
    id: UUID
    status: Literal["queued", "running", "complete", "failed"] = "queued"
    mode: Literal["provisional", "two-judge"]
    stage: str = "Waiting to evaluate"
    votes: list[EvaluationVote] = Field(default_factory=list)
    outcome: EvaluationOutcome | None = None
    error: str | None = None


class EvaluationRun(EvaluationView):
    passage_id: UUID
    revision: int
    answer: str | None
    answer_hash: str
    updated_at: float = Field(default_factory=time)


class EvaluationStore:
    def __init__(self, redis_url: str) -> None:
        self.redis = Redis.from_url(redis_url)

    def create(self, job_id: UUID, run: EvaluationRun, lifetime: int) -> bool:
        return bool(self.redis.set(
            self._key(job_id, run.id), run.model_dump_json(), nx=True, ex=lifetime,
        ))

    def get(self, job_id: UUID, run_id: UUID) -> EvaluationRun | None:
        raw = self.redis.get(self._key(job_id, run_id))
        if raw is None:
            return None
        run = EvaluationRun.model_validate_json(raw)
        if run.status in {"queued", "running"} and time() - run.updated_at > _STALLED_AFTER_SECONDS:
            run.status = "failed"
            run.error = "The evaluation stopped responding. You can start a new run."
            run.answer = None
        return run

    def claim(self, job_id: UUID, run_id: UUID) -> bool:
        key = self._key(job_id, run_id)
        lifetime = self.redis.ttl(key)
        return lifetime > 0 and bool(self.redis.set(key + ":worker", "1", nx=True, ex=lifetime))

    def save(self, job_id: UUID, run: EvaluationRun) -> None:
        run.updated_at = time()
        self.redis.set(self._key(job_id, run.id), run.model_dump_json(), xx=True, keepttl=True)

    @staticmethod
    def _key(job_id: UUID, run_id: UUID) -> str:
        return f"redacted:archive-evaluation:{job_id}:{run_id}"


def saved_archive_prediction(job: AnalysisJob | None) -> PredictionRecord:
    message = "Choose a saved archive prediction to evaluate"
    if job is None or job.status != AnalysisStatus.COMPLETE.value:
        raise ValueError(message)
    try:
        prediction = PredictionRecord.model_validate(job.prediction_payload)
    except ValidationError as error:
        raise ValueError(message) from error
    if (
        prediction.prediction_basis == PredictionBasis.MODEL_ONLY_V1
        or prediction.prediction_basis.value != job.prediction_basis
        or str(prediction.passage_id) != job.passage_id
    ):
        raise ValueError(message)
    return prediction


def execute_evaluation(
    settings: Settings, database: Database, store: EvaluationStore, job_id: UUID, run_id: UUID,
) -> None:
    run = store.get(job_id, run_id)
    if run is None or run.status != "queued" or not store.claim(job_id, run_id):
        return
    answer, run.answer = run.answer, None
    run.status = "running"
    run.stage = "Judging prediction"
    store.save(job_id, run)

    def record_vote(model: str, label: JudgeLabel) -> None:
        run.votes.append(EvaluationVote(model=model, label=label))
        store.save(job_id, run)

    try:
        if not settings.allow_paid_model_calls or not settings.openai_api_key or not answer:
            raise ValueError("Model access is unavailable")
        if run.mode == "two-judge" and not settings.anthropic_api_key:
            raise ValueError("The second judge is unavailable")
        with database.session_factory() as session:
            job = session.get(AnalysisJob, str(job_id), options=[load_only(
                AnalysisJob.status, AnalysisJob.passage_id, AnalysisJob.passage_revision,
                AnalysisJob.prediction_basis, AnalysisJob.prediction_payload,
            )])
            saved = saved_archive_prediction(job)
            passage = PassageRepository(session).get_live(run.passage_id)
            if (
                job is None or passage is None or saved.passage_id != passage.id
                or passage.revision != run.revision or job.passage_revision != run.revision
            ):
                raise ValueError("The selected passage changed or expired")
            artifact = VisibleExampleRepository(session).get_current(passage.id, passage.revision)
            if artifact is None:
                raise ValueError("Prepare this passage again before evaluation")
            example = artifact_example(artifact)
            artifact_id = artifact.id

        def require_current() -> None:
            with database.session_factory() as session:
                current = PassageRepository(session).get_live(run.passage_id)
                artifact = VisibleExampleRepository(session).get_current(run.passage_id, run.revision)
                if current is None or current.revision != run.revision or artifact is None or artifact.id != artifact_id:
                    raise ValueError("The selected passage changed or expired")

        with ExitStack() as clients:
            openai_key = settings.openai_api_key.get_secret_value()
            openai = clients.enter_context(httpx.Client(
                base_url="https://api.openai.com/v1", timeout=180.0,
                headers={"Authorization": f"Bearer {openai_key}"},
            ))
            opus = None
            if run.mode == "two-judge" and settings.anthropic_api_key:
                opus = clients.enter_context(httpx.Client(
                    base_url="https://api.anthropic.com", timeout=180.0,
                    headers={
                        "x-api-key": settings.anthropic_api_key.get_secret_value(),
                        "anthropic-version": "2023-06-01",
                    },
                ))
            run.outcome = judge_archive_prediction(
                example=example, answer=answer, prediction=saved.prediction,
                transport=OpenAIHttpTransport(openai_key, client=openai),
                opus=opus, require_current=require_current, record_vote=record_vote,
            )
        run.status = "complete"
        run.stage = "Evaluation complete"
    except Exception as error:
        run.status = "failed"
        run.error = _failure_message(error)
        logger.warning("Evaluation failed (%s)", type(error).__name__)
    store.save(job_id, run)


def _failure_message(error: Exception) -> str:
    if isinstance(error, ModelGatewayError):
        if error.code == "spend_cap_exceeded":
            return "The current spending limit was reached."
        if error.code.startswith("judge_") or error.code in {"provider_refusal", "provider_model_mismatch"}:
            return "A model could not finish scoring this passage."
        return "The model could not complete the evaluation."
    if isinstance(error, ValueError):
        return str(error)
    return "The evaluation could not be completed."
