from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import ExitStack
from time import time
from typing import Literal
from uuid import UUID

import httpx
from pydantic import BaseModel, Field
from redis import Redis

from redacted_backend.config import Settings
from redacted_backend.db.base import Database
from redacted_backend.db.repositories.passages import PassageRepository
from redacted_backend.db.repositories.visible_examples import VisibleExampleRepository, artifact_example
from redacted_backend.domain.analysis import PredictionBasis
from redacted_backend.evaluation import _evaluate, _judge_window, _require_archive
from redacted_backend.jobs.orchestrator import AnalysisOrchestrator
from redacted_backend.models.openai_gateway import ModelGatewayError, OpenAIHttpTransport
from redacted_backend.models.prediction_judges import JudgeLabel
from redacted_backend.retrieval.context_query import prepare_context_query


logger = logging.getLogger(__name__)
_STALLED_AFTER_SECONDS = 900


class EvaluationVote(BaseModel):
    arm: Literal["closed-book", "archive-assisted"]
    model: str
    label: JudgeLabel


class EvaluationView(BaseModel):
    id: UUID
    status: Literal["queued", "running", "complete", "failed"] = "queued"
    mode: Literal["provisional", "two-judge"]
    stage: str = "Waiting to evaluate"
    closed_book: str | None = None
    with_archive: str | None = None
    votes: list[EvaluationVote] = Field(default_factory=list)
    outcome: str | None = None
    error: str | None = None


class EvaluationRun(EvaluationView):
    passage_id: UUID
    revision: int
    basis: PredictionBasis
    answer: str | None
    answer_hash: str
    updated_at: float = Field(default_factory=time)
    evidence: dict | None = None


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
        return f"redacted:evaluation:{job_id}:{run_id}"


def execute_evaluation(
    settings: Settings, database: Database, store: EvaluationStore, job_id: UUID, run_id: UUID,
    get_runtime: Callable[[PredictionBasis], AnalysisOrchestrator],
) -> None:
    run = store.get(job_id, run_id)
    if run is None or run.status != "queued" or not store.claim(job_id, run_id):
        return
    answer, run.answer = run.answer, None
    run.status = "running"
    store.save(job_id, run)

    def record(event: str, fields: dict) -> None:
        if event == "generation_request":
            run.stage = {
                "closed-book": "Predicting closed book",
                "archive-query": "Preparing archive search",
                "archive-assisted": "Predicting with archive",
            }[fields["arm"]]
        elif event == "closed_book_prediction":
            run.closed_book = fields["prediction"]
        elif event == "archive_prediction":
            run.with_archive = fields["prediction"]
        elif event == "judge_request":
            run.stage = "Judging closed book" if fields["arm"] == "closed-book" else "Judging archive prediction"
        elif event == "judgment":
            run.votes.append(EvaluationVote.model_validate(fields))
        elif event == "retrieval":
            trace = fields["trace"]
            run.evidence = {
                "context_query": fields["context_query"],
                "own_query": fields["own_query"],
                "document_ids": [document["document_id"] for document in trace["documents"]],
                "model_evidence": trace["serialized_documents"],
            }
        store.save(job_id, run)

    try:
        if not settings.allow_paid_model_calls or not settings.openai_api_key or not answer:
            raise ValueError("Model access is unavailable")
        if run.mode == "two-judge" and not settings.anthropic_api_key:
            raise ValueError("The second judge is unavailable")
        with database.session_factory() as session:
            passage = PassageRepository(session).get_live(run.passage_id)
            if passage is None or passage.revision != run.revision:
                raise ValueError("The selected passage changed or expired")
            artifact = VisibleExampleRepository(session).get_current(passage.id, passage.revision)
            if artifact is None:
                raise ValueError("Prepare this passage again before evaluation")
            example = artifact_example(artifact)
            artifact_id = artifact.id
        _require_archive(settings, run.basis)
        around = _judge_window(example)
        example = example.model_copy(update={"context_window": around})
        if run.basis != PredictionBasis.MODEL_ONLY_V1:
            prepare_context_query(example)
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
            run.outcome = _evaluate(
                settings=settings, database=database, basis=run.basis, example=example,
                passage=passage, artifact_id=artifact_id, around=around, answer=answer,
                run_id=run.id, transport=OpenAIHttpTransport(openai_key, client=openai),
                opus=opus, record=record, get_runtime=get_runtime,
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
