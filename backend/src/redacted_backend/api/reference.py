from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, HTTPException, Response, UploadFile
from pydantic import ValidationError
from pytesseract import TesseractNotFoundError

from redacted_backend.api.documents import _hash_stream, _pdf_limits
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
from redacted_backend.documents.reference_match import ReferenceMatch, match_reference
from redacted_backend.documents.validation import PdfValidationError, validate_pdf
from redacted_backend.domain.analysis import PredictionBasis
from redacted_backend.domain.retrieval import Bm25RetrievalTrace, RetrievalTrace
from redacted_backend.models.prompts import (
    render_model_only_prediction_prompt,
    render_prediction_prompt,
)


def create_reference_router(settings: Settings, database: Database | None) -> APIRouter:
    router = APIRouter()

    @router.get("/analysis/{job_id}/model-input")
    def model_input(job_id: UUID, response: Response) -> dict[str, str]:
        response.headers["Cache-Control"] = "no-store"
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
                prompt = render_prediction_prompt(example, trace_type.model_validate(job.retrieval_trace))
        except (ValidationError, OSError) as error:
            raise _input_unavailable() from error
        if prompt.sha256 != (job.prediction_payload or {}).get("prompt_sha256"):
            raise _input_unavailable()
        return {"input": prompt.text}

    @router.post("/analysis/{job_id}:match-reference")
    def compare_reference(
        job_id: UUID, file: Annotated[UploadFile, File()], response: Response,
    ) -> ReferenceMatch:
        response.headers["Cache-Control"] = "no-store"
        if file.content_type not in {"application/pdf", "application/x-pdf", "application/octet-stream"}:
            raise HTTPException(415, detail="Reference must be a PDF")
        _job, document, passage, example = _completed_example(database, job_id)
        sha256 = _hash_stream(file.file, settings.pdf_max_file_bytes)
        if sha256 == document.sha256:
            raise HTTPException(422, detail="Choose the later release")
        file.file.seek(0)
        with TemporaryDirectory(prefix="redacted-reference-") as directory:
            path = Path(directory) / "reference.pdf"
            with path.open("wb") as target:
                copyfileobj(file.file, target)
            try:
                validate_pdf(path, _pdf_limits(settings))
                result = match_reference(
                    path,
                    [word for word in example.visible_words if word.page_number == passage.page_number],
                    passage.rects,
                )
            except PdfValidationError as error:
                raise HTTPException(422, detail={"code": error.code, "message": error.message}) from error
            except (RuntimeError, TesseractNotFoundError) as error:
                raise HTTPException(422, detail="Reference text could not be read") from error
        _completed_example(database, job_id)
        return result

    return router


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
