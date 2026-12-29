from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from threading import Barrier, Event, Lock
from uuid import UUID, uuid4

import dramatiq
import pytest
from dramatiq.brokers.stub import StubBroker
from sqlalchemy import create_engine, event, select
from sqlalchemy.engine import make_url

from redacted_backend.api.analysis import _event_stream
from redacted_backend.db.base import Base, Database
from redacted_backend.db.models import StagedSpendClaim, StagedSpendLedger
from redacted_backend.db.repositories.analysis import AnalysisJobRepository
from redacted_backend.db.repositories.documents import DocumentRepository
from redacted_backend.db.repositories.passages import PassageRepository
from redacted_backend.db.repositories.visible_examples import VisibleExampleRepository
from redacted_backend.documents.preparation import PreparedVisibleContext
from redacted_backend.domain.analysis import AnalysisJobRecord, PredictionBasis
from redacted_backend.domain.documents import VisibleDateEvidence
from redacted_backend.domain.passages import PassageRect
from redacted_backend.domain.visible_examples import LengthEstimate, VisibleExample
from redacted_backend.jobs.generation_store import AnalysisGenerationStore
from redacted_backend.jobs.orchestrator import AnalysisOrchestrator
from redacted_backend.jobs.spend_budget import ProviderSpendBudget, SpendBudgetError
from redacted_backend.models.openai_gateway import OpenAIGateway, ProviderHttpResponse
from redacted_backend.retrieval.context_query import prepare_context_query
from redacted_backend.retrieval.service import Bm25RetrievalService
from redacted_backend.retrieval.types import RankedChunk
from redacted_backend.scientific_config import ScientificConfig
from tests.documents.factories import word


@pytest.fixture
def postgres_database():
    url = os.environ.get("REDACTED_TEST_POSTGRES_URL")
    if url is None:
        pytest.skip("Set REDACTED_TEST_POSTGRES_URL for the PostgreSQL concurrency tests")
    admin = create_engine(url)
    schema = f"parallel_test_{uuid4().hex}"
    with admin.begin() as connection:
        connection.exec_driver_sql(f"CREATE SCHEMA {schema}")
    test_url = make_url(url).update_query_dict({"options": f"-csearch_path={schema}"})
    database = Database.connect(test_url.render_as_string(hide_password=False))
    try:
        Base.metadata.create_all(database.engine)
        yield database
    finally:
        database.engine.dispose()
        with admin.begin() as connection:
            connection.exec_driver_sql(f"DROP SCHEMA {schema} CASCADE")
        admin.dispose()


def _schedule_jobs(
    database: Database,
    count: int,
    basis: PredictionBasis = PredictionBasis.MODEL_ONLY_V1,
) -> tuple[UUID, list[AnalysisJobRecord], int]:
    with database.session_factory() as session, session.begin():
        document = DocumentRepository(session).create(
            filename="parallel-fixture.pdf",
            sha256="a" * 64,
            media_type="application/pdf",
            page_count=1,
            storage_key="parallel-fixture",
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
        passages = [
            PassageRepository(session).create(
                document_id=document.id,
                label=f"Passage {index + 1}",
                page_number=1,
                rects=[PassageRect(x=0.2, y=0.1 + 0.12 * index, width=0.2, height=0.04)],
            )
            for index in range(count)
        ]
        repository = AnalysisJobRepository(session)
        jobs = [
            repository.schedule(
                passage_id=passage.id,
                document_id=document.id,
                passage_revision=passage.revision,
                idempotency_key=f"parallel-{index}",
                blockers=[],
                prediction_basis=basis,
            )
            for index, passage in enumerate(passages)
        ]
        cursor = repository.events_after(document.id, 0)[-1].id
        return document.id, jobs, cursor


def _complete(repository: AnalysisJobRepository, job: AnalysisJobRecord) -> None:
    repository.complete(
        job.id,
        {
            "prediction": f"Prediction for {job.passage_id}",
            "prediction_basis": job.prediction_basis.value,
            "provider_response_id": f"fake-{job.id}",
            "prompt_sha256": "a" * 64,
            "request_sha256": "b" * 64,
            "retrieval_trace_sha256": None,
            "usage": {"input_tokens": 100, "output_tokens": 5},
            "estimated_cost_usd": 0.001,
            "pricing_version": "test",
        },
        page_number=1,
        model_name="test-model",
    )


def _predictions(frames: list[str]) -> list[str]:
    return [
        json.loads(frame.split("data: ", 1)[1])["passage_id"]
        for frame in frames
        if "\nevent: passage.prediction\n" in frame
    ]


def test_concurrent_results_remain_visible_when_the_stream_reconnects(postgres_database):
    database = postgres_database
    document_id, jobs, after = _schedule_jobs(database, 2)
    later_started = Event()

    def finish_first_passage():
        with database.session_factory() as session, session.begin():
            later_started.set()
            _complete(AnalysisJobRepository(session), jobs[0])

    # Passage 2 finishes generation before Passage 1 and pauses before commit.
    with ThreadPoolExecutor(max_workers=1) as executor:
        with database.session_factory() as session, session.begin():
            _complete(AnalysisJobRepository(session), jobs[1])
            later = executor.submit(finish_first_passage)
            assert later_started.wait(timeout=5)
            with pytest.raises(TimeoutError):
                later.result(timeout=0.5)
        later.result(timeout=5)

    stream = _event_stream(database, document_id, after)
    first = next(stream)
    stream.close()
    cursor = int(first.splitlines()[0].removeprefix("id: "))
    resumed = list(_event_stream(database, document_id, cursor))
    assert _predictions([first]) == [str(jobs[1].passage_id)]
    assert _predictions(resumed) == [str(jobs[0].passage_id)]


def test_stream_delivers_a_result_committed_during_its_terminal_check(
    postgres_database, monkeypatch
):
    database = postgres_database
    document_id, jobs, after = _schedule_jobs(database, 1)
    original = AnalysisJobRepository.document_is_terminal

    def finish_during_check(repository, document_id, job_ids=None):
        with database.session_factory() as session, session.begin():
            _complete(AnalysisJobRepository(session), jobs[0])
        return original(repository, document_id, job_ids)

    monkeypatch.setattr(
        AnalysisJobRepository, "document_is_terminal", finish_during_check
    )
    frames = list(_event_stream(database, document_id, after, [jobs[0].id]))
    assert _predictions(frames) == [str(jobs[0].passage_id)]


def test_four_concurrent_first_reservations_obey_the_spending_cap(postgres_database):
    database = postgres_database
    budget = ProviderSpendBudget(database, cap_usd=Decimal("0.65"))
    all_read_empty = Barrier(4, timeout=5)
    count_lock = Lock()
    first_reads = 0

    def synchronize_first_ledger_reads(
        _conn, _cursor, statement, _parameters, _context, _executemany
    ):
        nonlocal first_reads
        if "FROM staged_spend_ledgers" not in statement or "FOR UPDATE" not in statement:
            return
        with count_lock:
            first_reads += 1
            synchronize = first_reads <= 4
        if synchronize:
            all_read_empty.wait()

    def reserve(index):
        try:
            assert budget.reserve(f"query:{index}", str(index), "a" * 64, Decimal("0.30"))
        except SpendBudgetError as error:
            return error.code
        return "reserved"

    event.listen(database.engine, "after_cursor_execute", synchronize_first_ledger_reads)
    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            outcomes = list(executor.map(reserve, range(4)))
    finally:
        event.remove(database.engine, "after_cursor_execute", synchronize_first_ledger_reads)

    assert sorted(outcomes) == ["reserved", "reserved", "spend_cap_exceeded", "spend_cap_exceeded"]
    with database.session_factory() as session:
        assert session.scalars(select(StagedSpendLedger)).one().committed_microusd == 600_000
        assert len(session.scalars(select(StagedSpendClaim)).all()) == 2


def test_four_archive_jobs_overlap_and_another_starts_when_a_slot_frees(postgres_database):
    database = postgres_database
    basis = PredictionBasis.BEST_AVAILABLE_FOIARCHIVE_BM25_V1
    document_id, jobs, after = _schedule_jobs(database, 5, basis)
    scientific = ScientificConfig(top_chunks_per_list=1, top_documents=1)

    with database.session_factory() as session, session.begin():
        for job in jobs:
            example = VisibleExample(
                passage_id=job.passage_id,
                document_id=document_id,
                document_date=date(1945, 5, 8),
                before_target="The Paris foreign ministers met. ",
                after_target=" witnessed the regional treaty discussions.",
                context_window="Paris foreign ministers [[TARGET]] regional treaty discussions",
                length_cue=LengthEstimate(
                    estimated_words=4, bucket="a few words",
                    median_character_width=0.01, median_characters_per_word=5,
                    line_capacities=[10],
                ),
                visible_words=[],
                serialization_version="visible-transcript-v1",
            )
            VisibleExampleRepository(session).save(
                PreparedVisibleContext(
                    example=example, confirmed_mask_count=5, visible_word_count=9,
                    date_evidence=VisibleDateEvidence(
                        value=example.document_date, page_number=1, line_text="1945-05-08",
                        words=[word("1945-05-08", x=0.1, y=0.05)],
                    ),
                ),
                prepare_context_query(example, scientific),
                passage_revision=job.passage_revision,
            )

    first_wave_arrived = Event()
    first_four_at_provider = Barrier(4, action=first_wave_arrived.set, timeout=10)
    fifth_started = Event()
    ordinal = {str(job.id): index for index, job in enumerate(jobs)}

    class FakeProvider:
        def count_input_tokens(self, _request):
            return 100

        def create_response(self, _request, *, client_request_id):
            job_id, stage = client_request_id.rsplit(":", 1)
            index = ordinal[job_id]
            if stage == "query" and index < 4:
                first_four_at_provider.wait()
            if stage == "query" and index == 4:
                fifth_started.set()
            if stage == "prediction" and index == 0:
                assert fifth_started.wait(timeout=8)
            output = (
                "Paris foreign ministers regional treaty"
                if stage == "query"
                else f"Predicted phrase for passage {index + 1}."
            )
            return ProviderHttpResponse(
                body={
                    "id": client_request_id, "status": "completed", "model": "gpt-6-astra",
                    "output": [{"type": "message", "role": "assistant",
                                "content": [{"type": "output_text", "text": output}]}],
                    "usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
                },
                request_id=f"fake-{client_request_id}",
            )

    class FakeArchive:
        def search(self, query, limit, *, query_kind):
            return [RankedChunk(
                chunk_id="f" * 64, document_id="archive-record-1", ordinal=0,
                title="Treaty proceedings", corpus="test", source_url=None,
                classification=None, authored=None, doc_lang=None,
                text="An archived record about a treaty signing.",
                rank=1, score=1.0, retriever="bm25", query_kind=query_kind,
                query_sha256=sha256(query.encode()).hexdigest(),
                index_manifest_hash="e" * 64, corpus_manifest_hash="d" * 64,
            )]

    orchestrator = AnalysisOrchestrator(
        database=database,
        model=OpenAIGateway(
            transport=FakeProvider(),
            store=AnalysisGenerationStore(database),
            spend_budget=ProviderSpendBudget(database, cap_usd=Decimal("10.0")),
            scientific=scientific,
        ),
        retrieval=Bm25RetrievalService(bm25=FakeArchive(), scientific=scientific),
        prediction_basis=basis,
        scientific=scientific,
    )
    broker = StubBroker()
    analyze = dramatiq.actor(orchestrator.run, broker=broker, actor_name="analyze_test", max_retries=0)
    worker = dramatiq.Worker(broker, worker_threads=4, worker_timeout=50)
    for job in jobs[:4]:
        analyze.send(str(job.id))
    worker.start()
    try:
        assert first_wave_arrived.wait(timeout=10)
        analyze.send(str(jobs[4].id))
        broker.join(analyze.queue_name, timeout=20_000, fail_fast=True)
    finally:
        worker.stop(timeout=20_000)

    with database.session_factory() as session:
        repository = AnalysisJobRepository(session)
        assert {repository.get(job.id).status for job in jobs} == {"complete"}
        claims = session.scalars(select(StagedSpendClaim)).all()
        assert len(claims) == 10
        assert {claim.state for claim in claims} == {"settled"}
    received = _predictions(list(_event_stream(database, document_id, after)))
    assert sorted(received) == sorted(str(job.passage_id) for job in jobs)
    assert received[0] != str(jobs[0].passage_id)
