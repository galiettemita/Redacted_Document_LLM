from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from collections.abc import Callable
from typing import Protocol
from uuid import UUID

from sqlalchemy import text

from redacted_backend.db.base import Database
from redacted_backend.db.models import AnalysisJob, Document, Passage
from redacted_backend.db.repositories.analysis import AnalysisJobRepository
from redacted_backend.db.repositories.visible_examples import (
    VisibleExampleRepository,
    artifact_example,
)
from redacted_backend.domain.analysis import AnalysisStatus, PredictionBasis
from redacted_backend.domain.documents import DocumentStatus
from redacted_backend.domain.passages import PassageStatus
from redacted_backend.domain.predictions import PredictionRecord, QueryResult
from redacted_backend.domain.retrieval import (
    Bm25RetrievalTrace,
    RetrievalTrace,
    RetrievalTraceLike,
)
from redacted_backend.domain.visible_examples import VisibleExample
from redacted_backend.models.openai_gateway import ModelGatewayError
from redacted_backend.scientific_config import ScientificConfig


class ModelGateway(Protocol):
    def generate_query(
        self,
        example: VisibleExample,
        idempotency_key: str,
        *,
        before_generation: Callable[[], bool] | None = None,
    ) -> QueryResult: ...

    def generate_prediction(
        self,
        example: VisibleExample,
        retrieval: RetrievalTraceLike,
        idempotency_key: str,
        *,
        prediction_basis: PredictionBasis,
        before_generation: Callable[[], bool] | None = None,
    ) -> PredictionRecord: ...

    def generate_model_only_prediction(
        self,
        example: VisibleExample,
        idempotency_key: str,
        *,
        before_generation: Callable[[], bool] | None = None,
    ) -> PredictionRecord: ...


class RetrievalService(Protocol):
    def retrieve_realistic(
        self,
        example: VisibleExample,
        own_query: str,
    ) -> RetrievalTraceLike: ...


class AnalysisOrchestrator:
    """Resume one revision-bound job from its last durable stage boundary."""

    def __init__(
        self,
        *,
        database: Database,
        model: ModelGateway,
        retrieval: RetrievalService | None,
        prediction_basis: PredictionBasis | None = None,
        scientific: ScientificConfig | None = None,
    ) -> None:
        self.database = database
        self.model = model
        self.retrieval = retrieval
        self.prediction_basis = prediction_basis
        self.scientific = scientific or ScientificConfig()

    def run(self, job_id: UUID | str) -> None:
        job_key = str(job_id)
        with _execution_lock(self.database, job_key) as acquired:
            if not acquired:
                return
            try:
                self._run_locked(job_key)
            except ModelGatewayError as error:
                if error.code == "analysis_cancelled":
                    return
                raise

    def _run_locked(self, job_key: str) -> None:
        with self.database.session_factory() as session, session.begin():
            record = AnalysisJobRepository(session).start(job_key)
        if record is None or record.status in {
            AnalysisStatus.BLOCKED,
            AnalysisStatus.COMPLETE,
            AnalysisStatus.FAILED,
            AnalysisStatus.CANCELLED,
        }:
            return
        if (
            self.prediction_basis is not None
            and record.prediction_basis != self.prediction_basis
        ):
            raise RuntimeError(
                "Analysis runtime prediction basis does not match the scheduled job"
            )

        current = self._current(job_key)
        if current is None:
            return
        example, page_number = current

        if record.prediction_basis == PredictionBasis.MODEL_ONLY_V1:
            self._run_model_only(job_key, example, page_number)
            return
        if self.retrieval is None:
            raise RuntimeError("Retrieval runtime is unavailable for this job basis")

        query = self._stored_query(job_key)
        if query is None:
            query = self.model.generate_query(
                example,
                f"{job_key}:query",
                before_generation=lambda: self._still_current(job_key),
            )
            if not self._still_current(job_key):
                return
            with self.database.session_factory() as session, session.begin():
                AnalysisJobRepository(session).save_query(
                    job_key,
                    query.model_dump(mode="json"),
                )

        if not self._still_current(job_key):
            return
        trace = self._stored_trace(job_key, record.prediction_basis)
        if trace is None:
            trace = self.retrieval.retrieve_realistic(example, query.query)
            if not self._still_current(job_key):
                return
            with self.database.session_factory() as session, session.begin():
                AnalysisJobRepository(session).save_retrieval_trace(
                    job_key,
                    trace.model_dump(mode="json"),
                )

        if not self._still_current(job_key):
            return
        prediction = self._stored_prediction(job_key)
        if prediction is None:
            prediction = self.model.generate_prediction(
                example,
                trace,
                f"{job_key}:prediction",
                prediction_basis=record.prediction_basis,
                before_generation=lambda: self._still_current(job_key),
            )
        _validate_prediction(prediction, example, record.prediction_basis)
        if not self._still_current(job_key):
            return
        with self.database.session_factory() as session, session.begin():
            AnalysisJobRepository(session).complete(
                job_key,
                prediction.model_dump(mode="json"),
                page_number=page_number,
                model_name=self.scientific.model,
            )

    def _run_model_only(
        self,
        job_key: str,
        example: VisibleExample,
        page_number: int,
    ) -> None:
        prediction = self._stored_prediction(job_key)
        if prediction is None:
            prediction = self.model.generate_model_only_prediction(
                example,
                f"{job_key}:prediction",
                before_generation=lambda: self._still_current(job_key),
            )
        _validate_prediction(prediction, example, PredictionBasis.MODEL_ONLY_V1)
        if not self._still_current(job_key):
            return
        with self.database.session_factory() as session, session.begin():
            AnalysisJobRepository(session).complete(
                job_key,
                prediction.model_dump(mode="json"),
                page_number=page_number,
                model_name=self.scientific.model,
            )

    def _current(self, job_id: str) -> tuple[VisibleExample, int] | None:
        with self.database.session_factory() as session:
            job = session.get(AnalysisJob, job_id)
            if job is None:
                return None
            if job.status in {
                AnalysisStatus.BLOCKED.value,
                AnalysisStatus.COMPLETE.value,
                AnalysisStatus.FAILED.value,
                AnalysisStatus.CANCELLED.value,
            }:
                return None
            passage = session.get(Passage, job.passage_id)
            document = session.get(Document, job.document_id)
            if passage is None or passage.status == PassageStatus.DELETED.value:
                reason = (
                    "passage_deleted",
                    "Passage was deleted before analysis completed",
                )
            elif (
                document is None
                or document.status == DocumentStatus.DELETED.value
                or _as_utc(document.expires_at) <= datetime.now(UTC)
            ):
                reason = (
                    "document_deleted",
                    "Document was deleted before analysis completed",
                )
            elif passage.revision != job.passage_revision:
                reason = (
                    "passage_revision_changed",
                    "Passage revision changed before analysis completed",
                )
            else:
                artifact = VisibleExampleRepository(session).get_current(
                    passage.id,
                    passage.revision,
                )
                if artifact is not None:
                    return artifact_example(artifact), passage.page_number
                reason = (
                    "visible_context_invalidated",
                    "Visible-only context was invalidated before analysis completed",
                )
        self._cancel(job_id, *reason)
        return None

    def _still_current(self, job_id: str) -> bool:
        return self._current(job_id) is not None

    def _cancel(self, job_id: str, code: str, detail: str) -> None:
        with self.database.session_factory() as session, session.begin():
            AnalysisJobRepository(session).cancel(
                job_id,
                code=code,
                detail=detail,
            )

    def _stored_query(self, job_id: str) -> QueryResult | None:
        payload = self._payload(job_id, "query_payload")
        return QueryResult.model_validate(payload) if payload is not None else None

    def _stored_trace(
        self,
        job_id: str,
        prediction_basis: PredictionBasis,
    ) -> RetrievalTraceLike | None:
        payload = self._payload(job_id, "retrieval_trace")
        if payload is None:
            return None
        if prediction_basis == PredictionBasis.BEST_AVAILABLE_FOIARCHIVE_BM25_V1:
            return Bm25RetrievalTrace.model_validate(payload)
        return RetrievalTrace.model_validate(payload)

    def _stored_prediction(self, job_id: str) -> PredictionRecord | None:
        payload = self._payload(job_id, "prediction_payload")
        return PredictionRecord.model_validate(payload) if payload is not None else None

    def _payload(self, job_id: str, field: str) -> dict[str, object] | None:
        with self.database.session_factory() as session:
            job = session.get(AnalysisJob, job_id)
            if job is None:
                return None
            payload = getattr(job, field)
            if payload is not None and payload.get("_generation_state") == "claimed":
                return None
            return payload


def _validate_prediction(
    prediction: PredictionRecord,
    example: VisibleExample,
    expected_basis: PredictionBasis,
) -> None:
    if prediction.passage_id != example.passage_id:
        raise RuntimeError("Model prediction passage does not match the scheduled passage")
    if prediction.prediction_basis != expected_basis:
        raise RuntimeError("Model prediction basis does not match the scheduled job")


@contextmanager
def _execution_lock(database: Database, job_id: str) -> Iterator[bool]:
    """Use a crash-safe PostgreSQL session lock to suppress duplicate workers."""

    if database.engine.dialect.name != "postgresql":
        yield True
        return
    with database.engine.connect() as connection:
        acquired = bool(
            connection.execute(
                text("SELECT pg_try_advisory_lock(hashtext(:job_id))"),
                {"job_id": job_id},
            ).scalar_one()
        )
        try:
            yield acquired
        finally:
            if acquired:
                connection.execute(
                    text("SELECT pg_advisory_unlock(hashtext(:job_id))"),
                    {"job_id": job_id},
                )


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
