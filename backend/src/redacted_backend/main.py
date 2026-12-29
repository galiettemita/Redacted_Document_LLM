from contextlib import asynccontextmanager

from fastapi import FastAPI

from redacted_backend.api.analysis import create_analysis_router
from redacted_backend.api.context import create_context_router
from redacted_backend.api.documents import create_documents_router
from redacted_backend.api.passages import create_passages_router
from redacted_backend.api.readiness import create_readiness_router
from redacted_backend.api.reference import create_reference_router
from redacted_backend.config import Settings
from redacted_backend.db.base import Database
from redacted_backend.jobs.queue import AnalysisDispatcher, DramatiqAnalysisDispatcher
from redacted_backend.jobs.retention import RetentionScheduler
from redacted_backend.observability import install_log_redaction
from redacted_backend.storage.local import LocalDocumentStore


def create_app(
    settings: Settings | None = None,
    *,
    analysis_dispatcher: AnalysisDispatcher | None = None,
) -> FastAPI:
    install_log_redaction()
    resolved_settings = settings or Settings()
    database = (
        Database.connect(resolved_settings.database_url)
        if resolved_settings.database_url is not None
        else None
    )
    document_store = (
        LocalDocumentStore(resolved_settings.document_storage_root)
        if database is not None
        else None
    )
    retention = (
        RetentionScheduler(
            database,
            document_store,
            interval_seconds=resolved_settings.document_retention_sweep_seconds,
        )
        if database is not None and document_store is not None
        else None
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if retention is not None:
            retention.start()
        try:
            yield
        finally:
            if retention is not None:
                retention.stop()

    app = FastAPI(title=resolved_settings.app_name, lifespan=lifespan)
    dispatcher = analysis_dispatcher
    if dispatcher is None and resolved_settings.redis_url is not None:
        dispatcher = DramatiqAnalysisDispatcher(resolved_settings)
    app.state.database = database
    app.state.document_store = document_store
    app.state.retention_scheduler = retention
    app.include_router(
        create_readiness_router(resolved_settings, database),
        prefix="/v1",
    )
    app.include_router(
        create_documents_router(resolved_settings, database, document_store),
        prefix="/v1",
    )
    app.include_router(
        create_passages_router(database, document_store),
        prefix="/v1",
    )
    app.include_router(
        create_context_router(database, document_store),
        prefix="/v1",
    )
    app.include_router(
        create_analysis_router(resolved_settings, database, dispatcher),
        prefix="/v1",
    )
    app.include_router(create_reference_router(resolved_settings, database), prefix="/v1")
    return app


app = create_app()
