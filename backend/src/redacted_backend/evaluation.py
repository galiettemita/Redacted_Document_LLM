"""Run a one-passage, opt-in evaluation from a prepared upload."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, datetime
from getpass import getpass
from pathlib import Path
from uuid import UUID, uuid4

import httpx
from sqlalchemy import select

from redacted_backend.api.readiness import (
    resolve_best_available_corpus_readiness,
    resolve_corpus_readiness,
    resolve_staged_bm25_corpus_readiness,
)
from redacted_backend.config import Settings
from redacted_backend.db.base import Database
from redacted_backend.db.models import Document
from redacted_backend.db.repositories.passages import PassageRepository
from redacted_backend.db.repositories.visible_examples import (
    VisibleExampleRepository,
    artifact_example,
)
from redacted_backend.domain.analysis import PredictionBasis
from redacted_backend.domain.documents import DocumentStatus
from redacted_backend.domain.passages import PassageRecord
from redacted_backend.domain.visible_examples import VisibleExample
from redacted_backend.jobs.orchestrator import AnalysisOrchestrator
from redacted_backend.jobs.runtime import build_analysis_orchestrator
from redacted_backend.jobs.spend_budget import ProviderSpendBudget
from redacted_backend.models.openai_gateway import (
    InMemoryGenerationStore,
    OpenAIGateway,
    OpenAIHttpTransport,
)
from redacted_backend.models.prediction_judges import (
    OPUS_MODEL,
    SOL_MODEL,
    JudgeLabel,
    judge_with_opus,
    judge_with_sol,
)
from redacted_backend.models.prompts import render_prediction_judge_prompt
from redacted_backend.retrieval.context_query import prepare_context_query
from redacted_backend.scientific_config import ScientificConfig


_BASIS = {
    "closed-book": PredictionBasis.MODEL_ONLY_V1,
    "keyword": PredictionBasis.BEST_AVAILABLE_FOIARCHIVE_BM25_V1,
    "hybrid": PredictionBasis.BEST_AVAILABLE_FOIARCHIVE_V1,
    "paper": PredictionBasis.PAPER_EXACT_V1,
}
_STILL_REDACTED = re.compile(r"\[STILL\s+REDACTED\]", re.IGNORECASE)
_TARGET = "[[TARGET]]"
Record = Callable[[str, dict[str, object]], None]


def _find_example(
    database: Database, document: str, label: str,
) -> tuple[VisibleExample, PassageRecord, str]:
    with database.session_factory() as session:
        ids = session.scalars(
            select(Document.id).where(
                (Document.filename == document) | (Document.id == document),
                Document.status != DocumentStatus.DELETED.value,
                Document.expires_at > datetime.now(UTC),
            ).limit(2)
        ).all()
        if len(ids) != 1:
            raise ValueError("Use the file name of one active upload or its document ID")
        matches = [
            passage for passage in PassageRepository(session).list_live_for_document(ids[0])
            if passage.label.casefold() == label.casefold()
        ]
        if len(matches) != 1:
            raise ValueError(f"Choose one passage label shown for {document}")
        passage = matches[0]
        artifact = VisibleExampleRepository(session).get_current(passage.id, passage.revision)
        if artifact is None:
            raise ValueError("Wait for the site to finish preparing this passage")
        return artifact_example(artifact), passage, artifact.id


def _still_current(database: Database, original: PassageRecord, artifact_id: str) -> bool:
    with database.session_factory() as session:
        passage = PassageRepository(session).get_live(original.id)
        if passage is None or passage.revision != original.revision:
            return False
        artifact = VisibleExampleRepository(session).get_current(passage.id, passage.revision)
        return artifact is not None and artifact.id == artifact_id


def _judge_window(example: VisibleExample) -> str:
    paragraphs = example.context_window.split("\n\n")
    index = next(i for i, paragraph in enumerate(paragraphs) if _TARGET in paragraph)
    before, _, after = paragraphs[index].partition(_TARGET)
    start = max(0, index - 1) if not before.strip() else index
    end = index + 1 if after.strip() else index + 2
    return "\n\n".join(paragraphs[start:end])


def validate_reference_answer(answer: str) -> str:
    answer = answer.strip()
    revealed = _STILL_REDACTED.sub(" ", answer)
    if not any(char.isalnum() for char in revealed) or len(revealed.split()) > 90:
        raise ValueError("Choose a passage with 1 to 90 revealed words")
    return answer


def _require_archive(settings: Settings, basis: PredictionBasis) -> None:
    if basis == PredictionBasis.MODEL_ONLY_V1:
        return
    approvals = {
        PredictionBasis.BEST_AVAILABLE_FOIARCHIVE_BM25_V1: (
            settings.allow_staged_bm25_calls, resolve_staged_bm25_corpus_readiness,
        ),
        PredictionBasis.BEST_AVAILABLE_FOIARCHIVE_V1: (
            settings.allow_best_available_calls, resolve_best_available_corpus_readiness,
        ),
        PredictionBasis.PAPER_EXACT_V1: (
            settings.allow_paper_exact_calls, resolve_corpus_readiness,
        ),
    }
    approved, probe = approvals[basis]
    status = probe(settings)
    if not status.ready:
        raise ValueError(f"{basis.value} unavailable ({status.detail})")
    if not approved:
        raise ValueError(f"{basis.value} is available but its provider calls are disabled")


def _judge_prediction(
    *, arm: str, around: str, answer: str, prediction: str,
    transport: OpenAIHttpTransport, opus: httpx.Client | None,
    record: Record, require_current: Callable[[], None], progress: Callable[[str], None],
) -> tuple[JudgeLabel, ...]:
    prompt = render_prediction_judge_prompt(
        around=around, answer=answer, prediction=prediction,
    )
    require_current()
    record("judge_request", {"arm": arm, "model": SOL_MODEL, "prompt_sha256": prompt.sha256})
    sol_label, sol_result = judge_with_sol(transport, prompt)
    record("judgment", {"arm": arm, "label": sol_label, **sol_result})
    if opus is None:
        progress(f"{arm} provisional vote — GPT-6 Sol {sol_label}")
        return (sol_label,)

    require_current()
    record("judge_request", {"arm": arm, "model": OPUS_MODEL, "prompt_sha256": prompt.sha256})
    opus_label, opus_result = judge_with_opus(opus, prompt)
    record("judgment", {"arm": arm, "label": opus_label, **opus_result})
    progress(f"{arm} votes — GPT-6 Sol {sol_label}, Claude Opus 5.5 {opus_label}")
    return sol_label, opus_label


def _evaluate(
    *, settings: Settings, database: Database, basis: PredictionBasis,
    example: VisibleExample, passage: PassageRecord, artifact_id: str, around: str, answer: str,
    run_id: UUID, transport: OpenAIHttpTransport, opus: httpx.Client | None, record: Record,
    progress: Callable[[str], None] = lambda _message: None,
    get_runtime: Callable[[PredictionBasis], AnalysisOrchestrator] | None = None,
) -> str:
    def current() -> bool:
        return _still_current(database, passage, artifact_id)

    def require_current() -> None:
        if not current():
            raise ValueError("The selected passage changed or expired during the evaluation")

    scientific = ScientificConfig()
    model = OpenAIGateway(
        transport=transport,
        store=InMemoryGenerationStore(),
        spend_budget=ProviderSpendBudget(database, cap_usd=settings.effective_provider_spend_cap_usd),
        scientific=scientific,
    )
    record("generation_request", {"arm": "closed-book", "model": scientific.model})
    closed = model.generate_model_only_prediction(
        example, f"{run_id}:closed-book", before_generation=current,
    )
    record("closed_book_prediction", closed.model_dump(mode="json"))
    progress(f"Closed-book prediction\n{closed.prediction}")
    closed_votes = _judge_prediction(
        arm="closed-book", around=around, answer=answer, prediction=closed.prediction,
        transport=transport, opus=opus, record=record, require_current=require_current,
        progress=progress,
    )
    require_current()
    if opus is not None and JudgeLabel.SAME in closed_votes:
        return "set_aside_closed_book"
    if basis == PredictionBasis.MODEL_ONLY_V1:
        return (
            f"provisional_closed_book_{closed_votes[0]}"
            if opus is None else "closed_book_screen_passed"
        )

    runtime = (
        get_runtime(basis) if get_runtime is not None
        else build_analysis_orchestrator(settings, basis, database=database)
    )
    if runtime.retrieval is None:
        raise ValueError("Archive retrieval unavailable")
    record("generation_request", {"arm": "archive-query", "model": scientific.model})
    query = model.generate_query(example, f"{run_id}:own-query", before_generation=current)
    require_current()
    trace = runtime.retrieval.retrieve_realistic(example, query.query)
    record("retrieval", {
        "context_query": prepare_context_query(example, scientific).text,
        "own_query": query.query,
        "trace": trace.model_dump(mode="json"),
    })
    record("generation_request", {"arm": "archive-assisted", "model": scientific.model})
    assisted = model.generate_prediction(
        example, trace, f"{run_id}:archive-assisted",
        prediction_basis=basis, before_generation=current,
    )
    record("archive_prediction", assisted.model_dump(mode="json"))
    progress(f"Archive-assisted prediction\n{assisted.prediction}")
    archive_votes = _judge_prediction(
        arm="archive-assisted", around=around, answer=answer, prediction=assisted.prediction,
        transport=transport, opus=opus, record=record, require_current=require_current,
        progress=progress,
    )
    require_current()
    if opus is None:
        return f"provisional_archive_{archive_votes[0]}"
    return "correct" if all(vote == JudgeLabel.SAME for vote in archive_votes) else "not_correct"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate one prepared redaction with Andrew Tang's two judges.")
    parser.add_argument("--document", required=True, help="Exact uploaded PDF filename or document ID")
    parser.add_argument("--passage", required=True, help='Passage label, for example "Passage 7"')
    parser.add_argument("--basis", choices=_BASIS, default="keyword")
    parser.add_argument(
        "--openai-only", action="store_true",
        help="Preview with one OpenAI judge and provisional results",
    )
    parser.add_argument("--reports", type=Path, default=Path("var/paper-evaluation"))
    args = parser.parse_args()
    try:
        settings = Settings()
        if not settings.database_url or not settings.openai_api_key or not settings.allow_paid_model_calls:
            raise ValueError("Use the configured local backend with OpenAI calls enabled")
        database = Database.connect(settings.database_url)
        basis = _BASIS[args.basis]
        example, passage, artifact_id = _find_example(database, args.document, args.passage)
        _require_archive(settings, basis)
        around = _judge_window(example)
        example = example.model_copy(update={"context_window": around})
        if basis != PredictionBasis.MODEL_ONLY_V1:
            prepare_context_query(example)
        print(f"Selected {passage.label} on PDF page {passage.page_number} (revision {passage.revision})")
        print(around)
        answer = input("Paste only the verified text that fills this box, on one line. Leave blank to cancel.\n> ").strip()
        if not answer:
            return 0
        answer = validate_reference_answer(answer)
        if args.openai_only:
            print("OpenAI-only preview. GPT-6 Sol receives the nearby visible text, verified answer and prediction.")
        else:
            print("The judges receive the nearby visible text, verified answer and prediction. Judge calls bill both providers.")
        print(f"Selected archive mode is {args.basis}.")
        if input("Type run to start the paid evaluation.\n> ").strip().lower() != "run":
            return 0
        opus_session = nullcontext()
        if not args.openai_only:
            opus_key = os.environ.get("ANTHROPIC_API_KEY", "").strip() or getpass("Anthropic API key: ").strip()
            if not opus_key:
                raise ValueError("An Anthropic API key with Claude Opus 5.5 access is required")
            opus_session = httpx.Client(
                base_url="https://api.anthropic.com",
                headers={"x-api-key": opus_key, "anthropic-version": "2023-06-01"},
                timeout=180.0,
            )

        args.reports.mkdir(mode=0o700, parents=True, exist_ok=True)
        run_id = uuid4()
        path = args.reports / f"{run_id}.jsonl"
        with (
            open(path, "x", encoding="utf-8", opener=_private_file) as report,
            httpx.Client(
                base_url="https://api.openai.com/v1",
                headers={"Authorization": f"Bearer {settings.openai_api_key.get_secret_value()}"},
                timeout=180.0,
            ) as openai,
            opus_session as opus,
        ):
            def record(event: str, fields: dict[str, object]) -> None:
                report.write(json.dumps({"event": event, **fields}, ensure_ascii=False) + "\n")
                report.flush()
                os.fsync(report.fileno())

            print(f"Writing the report to {path.name}", flush=True)
            record("evaluation", {
                "protocol": (
                    "openai-only-preview-v1" if args.openai_only else "tang-appendix-f-pass-at-1-v1"
                ),
                "basis": basis,
                "document_id": str(example.document_id),
                "passage_id": str(example.passage_id),
                "passage_revision": passage.revision,
                "visible_example_id": artifact_id,
                "reference_source": "human_verified",
                "verified_answer": answer,
                "judge_context": around,
            })
            try:
                outcome = _evaluate(
                    settings=settings, database=database, basis=basis, example=example,
                    passage=passage, artifact_id=artifact_id, around=around,
                    answer=answer, run_id=run_id,
                    transport=OpenAIHttpTransport("", client=openai), opus=opus, record=record,
                    progress=lambda message: print(message, flush=True),
                )
            except (Exception, KeyboardInterrupt):
                record("incomplete", {})
                raise
            record("outcome", {"result": outcome})
            print(f"Evaluation result is {outcome.replace('_', ' ')}")
        return 0
    except (EOFError, KeyboardInterrupt):
        return 130
    except Exception as error:
        print(f"Evaluation stopped. {error}", file=sys.stderr)
        return 1


def _private_file(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


if __name__ == "__main__":
    raise SystemExit(main())
