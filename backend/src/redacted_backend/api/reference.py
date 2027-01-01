import json
import hashlib
from contextlib import closing
import re
from collections import defaultdict
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import Annotated
from uuid import UUID

import httpx
import pymupdf
from fastapi import APIRouter, File, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field, ValidationError
from pytesseract import TesseractNotFoundError
from redis import RedisError

from redacted_backend.api.documents import _hash_stream, _pdf_limits
from redacted_backend.api.readiness import resolve_worker_readiness
from redacted_backend.config import Settings
from redacted_backend.db.base import Database
from redacted_backend.db.models import AnalysisJob
from redacted_backend.db.repositories.documents import DocumentRepository
from redacted_backend.db.repositories.passages import PassageRepository
from redacted_backend.db.repositories.visible_examples import (
    ContextQueryArtifactConflictError,
    VisibleExampleRepository,
    artifact_example,
)
from redacted_backend.jobs.spend_budget import ProviderSpendBudget
from redacted_backend.models.openai_gateway import ModelGatewayError, OpenAIHttpTransport
from redacted_backend.documents.reference_document import ReferenceDocument
from redacted_backend.documents.reference_match import ReferenceMatch, match_reference
from redacted_backend.documents.validation import PdfValidationError, validate_pdf
from redacted_backend.domain.analysis import PredictionBasis
from redacted_backend.domain.passages import PassageRecord
from redacted_backend.domain.retrieval import Bm25RetrievalTrace, RetrievalTrace
from redacted_backend.evaluation import validate_reference_answer
from redacted_backend.jobs.evaluations import (
    EvaluationRun,
    EvaluationStore,
    EvaluationView,
    saved_archive_prediction,
)
from redacted_backend.jobs.queue import DramatiqAnalysisDispatcher
from redacted_backend.models.source_support import assess_context
from redacted_backend.models.prompts import (
    render_model_only_prediction_prompt,
    render_prediction_prompt,
)
from redacted_backend.storage.local import LocalDocumentStore


class PassageReferenceMatch(ReferenceMatch):
    revision: int


class EvaluationRequest(BaseModel):
    reference: str = Field(min_length=1, max_length=4000)


def _source_words(text: str) -> list[str]:
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    return re.findall(r"[^\W_]+", text.casefold())


def _support_phrases(answer: str, before: str, after: str) -> list[str]:
    # Require the complete answer alongside visible words bordering this box.
    answer_words = _source_words(answer)
    if not answer_words:
        return []
    left = _source_words(before.rsplit("[REDACTED]", 1)[-1])[-3:]
    right = _source_words(after.split("[REDACTED]", 1)[0])[:3]
    phrases = []
    if len(left) == 3:
        phrases.append(" " + " ".join(left + answer_words) + " ")
    if len(right) == 3:
        phrases.append(" " + " ".join(answer_words + right) + " ")
    return phrases


def create_reference_router(settings: Settings, database: Database | None) -> APIRouter:
    router = APIRouter()
    evaluations = EvaluationStore(settings.redis_url) if settings.redis_url else None
    evaluation_dispatcher = DramatiqAnalysisDispatcher(settings) if settings.redis_url else None

    def saved_input(job_id: UUID):
        trace = None
        job, _doc, _passage, example = _completed_example(database, job_id)
        try:
            if job.prediction_basis == PredictionBasis.MODEL_ONLY_V1.value:
                prompt = render_model_only_prediction_prompt(example)
            else:
                trace_type = (
                    Bm25RetrievalTrace
                    if job.prediction_basis == PredictionBasis.BEST_AVAILABLE_FOIARCHIVE_BM25_V1.value
                    else RetrievalTrace
                )
                trace = trace_type.model_validate(job.retrieval_trace)
                prompt = render_prediction_prompt(example, trace)
        except (ValidationError, OSError) as error:
            raise _input_unavailable() from error
        if prompt.sha256 != (job.prediction_payload or {}).get("prompt_sha256"):
            raise _input_unavailable()
        return prompt, trace, job, example

    @router.get("/analysis/{job_id}/model-input")
    def model_input(job_id: UUID, response: Response) -> dict[str, str]:
        response.headers["Cache-Control"] = "no-store"
        prompt, _, _, _ = saved_input(job_id)
        return {"input": prompt.text}

    def source_evidence(job_id):
        _, trace, job, example = saved_input(job_id)
        answer = job.prediction_payload["prediction"]
        phrases = _support_phrases(answer, example.before_target, example.after_target)
        titles, direct, remaining = {}, set(), []
        if trace is not None:
            ranked = {hit.chunk_id: hit for _, hits in trace.lists.named() for hit in hits}
            for document in trace.documents:
                for chunk in document.chunks:
                    hit = ranked.get(chunk.chunk_id)
                    if hit is None:
                        raise _input_unavailable()
                    titles[hit.document_id] = hit.title or hit.document_id
                    excerpt = " " + " ".join(_source_words(chunk.text)) + " "
                    if any(phrase in excerpt for phrase in phrases):
                        direct.add(hit.document_id)
                    else:
                        remaining.append((hit.document_id, chunk.text))
        return answer, example, titles, direct, [(k, v) for k, v in remaining if k not in direct]

    @router.get("/analysis/{job_id}/sources")
    def prediction_sources(job_id: UUID, response: Response) -> list[str]:
        response.headers["Cache-Control"] = "no-store"
        _, _, titles, direct, _ = source_evidence(job_id)
        return [name for key, name in titles.items() if key in direct]

    @router.post("/analysis/{job_id}/source-support")
    def source_support(job_id: UUID, response: Response):
        response.headers["Cache-Control"] = "no-store"
        answer, example, titles, direct, remaining = source_evidence(job_id)
        sources = [{"title": name, "kind": "direct"} for key, name in titles.items() if key in direct]
        if not remaining:
            return {"sources": sources, "context_available": True}
        if not (evaluations and settings.allow_paid_model_calls and settings.openai_api_key):
            return {"sources": sources, "context_available": False}
        cache = evaluations.redis
        key = f"redacted:source-support:v1:{job_id}"
        try:
            with cache.lock(key + ":lock", timeout=450, blocking_timeout=125):
                cached = cache.get(key)
                if cached is None:
                    with closing(OpenAIHttpTransport(settings.openai_api_key.get_secret_value())) as client:
                        indices = assess_context(
                            client, ProviderSpendBudget(database, cap_usd=settings.effective_provider_spend_cap_usd),
                            answer, example.before_target, example.after_target, [text for _, text in remaining],
                        )
                    ids = {remaining[i][0] for i in indices}
                    cache.set(key, json.dumps(sorted(ids)), ex=86400 * 7)
                else:
                    ids = set(json.loads(cached))
        except (ValueError, RedisError, ModelGatewayError, KeyError, TypeError, httpx.HTTPError):
            return {"sources": sources, "context_available": False}
        sources.extend({"title": name, "kind": "contextual"} for k, name in titles.items() if k in ids)
        return {"sources": sources, "context_available": True}

    @router.post("/analysis/{job_id}:match-reference")
    def compare_reference(
        job_id: UUID, file: Annotated[UploadFile, File()], response: Response,
    ) -> ReferenceMatch:
        response.headers["Cache-Control"] = "no-store"
        _job, document, passage, example = _completed_example(database, job_id)
        with _reference_pdf(file, settings, document.sha256) as path:
            result = match_reference(
                path,
                [word for word in example.visible_words if word.page_number == passage.page_number],
                passage.rects,
            )
        _completed_example(database, job_id)
        return result

    @router.post("/documents/{document_id}:match-reference")
    def compare_document_reference(
        document_id: UUID, file: Annotated[UploadFile, File()], response: Response,
    ) -> dict[UUID, PassageReferenceMatch]:
        response.headers["Cache-Control"] = "no-store"
        if database is None:
            raise HTTPException(503, detail="Comparison unavailable")
        with database.session_factory() as session:
            document = DocumentRepository(session).get_live(document_id)
            if document is None:
                raise HTTPException(404, detail="Document unavailable")
            passages = PassageRepository(session).list_live_for_document(document_id)
        by_page: dict[int, list[PassageRecord]] = defaultdict(list)
        for passage in passages:
            by_page[passage.page_number].append(passage)
        source_path = LocalDocumentStore(settings.document_storage_root).resolve(document.storage_key)
        matches = {}
        with _reference_pdf(file, settings, document.sha256) as path:
            with pymupdf.open(source_path) as source, pymupdf.open(path) as reference, ExitStack() as resources:
                client = (OpenAIHttpTransport(settings.openai_api_key.get_secret_value())
                          if settings.allow_paid_model_calls and settings.openai_api_key else None)
                if client is not None:
                    resources.callback(client.close)
                budget = ProviderSpendBudget(database, cap_usd=settings.effective_provider_spend_cap_usd)
                matcher = ReferenceDocument(source, reference, overlay_client=client, budget=budget)
                for page, targets in by_page.items():
                    results = matcher.match_page(page, [target.rects for target in targets])
                    for target, result in zip(targets, results, strict=True):
                        matches[target.id] = PassageReferenceMatch(
                            **result.model_dump(), revision=target.revision,
                        )

        with database.session_factory() as session:
            latest = DocumentRepository(session).get_live(document_id)
            if latest is None:
                raise HTTPException(404, detail="Document unavailable")
            if latest.mask_set_revision != document.mask_set_revision:
                raise HTTPException(409, detail="The marked passages changed during comparison")
        return matches

    @router.put("/analysis/{job_id}/evaluations/{run_id}", response_model=EvaluationView)
    def start_evaluation(
        job_id: UUID, run_id: UUID, body: EvaluationRequest, response: Response,
    ) -> EvaluationView:
        response.headers["Cache-Control"] = "no-store"
        if evaluations is None or evaluation_dispatcher is None:
            raise HTTPException(503, detail="The evaluation service is unavailable")
        if not settings.allow_paid_model_calls or not settings.openai_api_key:
            raise HTTPException(409, detail="Model access is unavailable")
        try:
            answer = validate_reference_answer(body.reference)
        except ValueError as error:
            raise HTTPException(422, detail=str(error)) from error
        job, document, passage, _ = _completed_example(database, job_id)
        try:
            saved_archive_prediction(job)
        except ValueError as error:
            raise HTTPException(409, detail=str(error)) from error
        answer_hash = hashlib.sha256(answer.encode()).hexdigest()
        try:
            run = evaluations.get(job_id, run_id)
            if run is None:
                if not resolve_worker_readiness(settings).ready:
                    raise HTTPException(503, detail="The evaluation worker is unavailable")
                expires_at = document.expires_at
                if expires_at.tzinfo is None:
                    expires_at = expires_at.replace(tzinfo=UTC)
                lifetime = int((expires_at - datetime.now(UTC)).total_seconds())
                if lifetime <= 0:
                    raise HTTPException(404, detail="This document has expired")
                run = EvaluationRun(
                    id=run_id,
                    passage_id=passage.id,
                    revision=passage.revision,
                    mode="two-judge" if settings.anthropic_api_key else "provisional",
                    answer=answer,
                    answer_hash=answer_hash,
                )
                if not evaluations.create(job_id, run, lifetime):
                    run = evaluations.get(job_id, run_id)
            if run is None or run.answer_hash != answer_hash:
                raise HTTPException(409, detail="The verified text changed. Start a new evaluation.")
            if run.status == "queued":
                evaluation_dispatcher.dispatch_evaluation(job_id, run_id)
        except RedisError as error:
            raise HTTPException(503, detail="Could not contact the evaluation service") from error
        return _evaluation_view(run)

    @router.get("/analysis/{job_id}/evaluations/{run_id}", response_model=EvaluationView)
    def evaluation_status(job_id: UUID, run_id: UUID, response: Response) -> EvaluationView:
        response.headers["Cache-Control"] = "no-store"
        if evaluations is None or database is None:
            raise HTTPException(503, detail="The evaluation service is unavailable")
        try:
            run = evaluations.get(job_id, run_id)
        except RedisError as error:
            raise HTTPException(503, detail="Could not contact the evaluation service") from error
        if run is None:
            raise HTTPException(404, detail="This evaluation is unavailable")
        with database.session_factory() as session:
            passage = PassageRepository(session).get_live(run.passage_id)
            if passage is None or passage.revision != run.revision:
                raise HTTPException(404, detail="The evaluated passage changed or expired")
        return _evaluation_view(run)

    return router


@contextmanager
def _reference_pdf(file: UploadFile, settings: Settings, original_sha256: str) -> Iterator[Path]:
    if file.content_type not in {"application/pdf", "application/x-pdf", "application/octet-stream"}:
        raise HTTPException(415, detail="Reference must be a PDF")
    if _hash_stream(file.file, settings.pdf_max_file_bytes) == original_sha256:
        raise HTTPException(422, detail="Choose the later release")
    file.file.seek(0)
    with TemporaryDirectory(prefix="redacted-reference-") as directory:
        path = Path(directory) / "reference.pdf"
        with path.open("wb") as target:
            copyfileobj(file.file, target)
        try:
            validate_pdf(path, _pdf_limits(settings))
            yield path
        except PdfValidationError as error:
            raise HTTPException(422, detail={"code": error.code, "message": error.message}) from error
        except (RuntimeError, TesseractNotFoundError) as error:
            raise HTTPException(422, detail="Reference text could not be read") from error


def _evaluation_view(run: EvaluationRun) -> EvaluationView:
    return EvaluationView.model_validate(run.model_dump(include=set(EvaluationView.model_fields)))


def _completed_example(database: Database | None, job_id: UUID):
    if database is None:
        raise HTTPException(503, detail="Comparison unavailable")
    with database.session_factory() as session:
        job = session.get(AnalysisJob, str(job_id))
        if job is None or job.status != "complete":
            raise HTTPException(404, detail="Saved prediction unavailable")
        passage = PassageRepository(session).get_live(job.passage_id)
        document = DocumentRepository(session).get_live(job.document_id)
        if (
            document is None
            or passage is None
            or passage.document_id != document.id
            or passage.revision != job.passage_revision
        ):
            raise HTTPException(404, detail="Saved prediction unavailable")
        artifact = VisibleExampleRepository(session).get_current(passage.id, passage.revision)
        if artifact is None:
            raise _input_unavailable()
        try:
            return job, document, passage, artifact_example(artifact)
        except ContextQueryArtifactConflictError as error:
            raise _input_unavailable() from error


def _input_unavailable() -> HTTPException:
    return HTTPException(409, detail="Verified model input unavailable")
