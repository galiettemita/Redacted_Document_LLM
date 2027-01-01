import asyncio

from sqlalchemy import func, select

from redacted_backend.db.models import AnalysisJob, Document
from redacted_backend.db.repositories.analysis import AnalysisJobRepository
from redacted_backend.db.repositories.visible_examples import VisibleExampleRepository, artifact_example
from redacted_backend.domain.analysis import PredictionBasis
from redacted_backend.models.prompts import render_model_only_prediction_prompt
from tests.api.test_context import create_test_app_and_passage, install_fake_preparation, request
from tests.pdf_fixtures import make_pdf


def test_saved_input_is_verified_and_reference_uses_no_generation(tmp_path, monkeypatch):
    app, document, passage = create_test_app_and_passage(tmp_path)
    install_fake_preparation(monkeypatch, calls=[])
    response = asyncio.run(request(app, "POST", f"/v1/passages/{passage.id}:prepare-context"))
    assert response.status_code == 200
    database = app.state.database
    with database.session_factory() as session, session.begin():
        repo = AnalysisJobRepository(session)
        saved = VisibleExampleRepository(session).get_current(passage.id, passage.revision)
        prompt = render_model_only_prediction_prompt(artifact_example(saved))
        job = repo.schedule(
            passage_id=passage.id, document_id=document.id, passage_revision=passage.revision,
            idempotency_key="reference-test", blockers=[], prediction_basis=PredictionBasis.MODEL_ONLY_V1,
        )
        repo.complete(job.id, {
            "prediction": "21 PM 4:36", "prediction_basis": "model_only_v1",
            "provider_response_id": "saved-test-response", "prompt_sha256": prompt.sha256,
            "request_sha256": "d" * 64, "retrieval_trace_sha256": None,
            "usage": {}, "estimated_cost_usd": 0, "pricing_version": "test",
        }, page_number=1, model_name="saved-test-model")

    matched = asyncio.run(request(
        app, "POST", f"/v1/analysis/{job.id}:match-reference",
        files={"file": ("reference.pdf", make_pdf(text="This unrelated reference has secret truth"), "application/pdf")},
    ))
    assert matched.status_code == 200
    assert matched.json() == {"status": "needs_review", "page": None, "text": None}
    response = asyncio.run(request(app, "GET", f"/v1/analysis/{job.id}/model-input"))
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {"input": prompt.text}

    with database.session_factory() as session, session.begin():
        assert session.scalar(select(func.count()).select_from(Document)) == 1
        assert session.scalar(select(func.count()).select_from(AnalysisJob)) == 1
        saved_job = session.get(AnalysisJob, str(job.id))
        saved_job.prediction_payload = {**saved_job.prediction_payload, "prompt_sha256": "0" * 64}
    mismatched = asyncio.run(request(app, "GET", f"/v1/analysis/{job.id}/model-input"))
    assert mismatched.status_code == 409


def test_uploaded_reference_matches_detected_passages_without_a_prediction(tmp_path):
    app, document, passage = create_test_app_and_passage(tmp_path)
    source = tmp_path / "stored-documents" / document.storage_key
    source.parent.mkdir(parents=True)
    source.write_bytes(make_pdf(text="Original visible bulletin"))
    response = asyncio.run(request(
        app, "POST", f"/v1/documents/{document.id}:match-reference",
        files={"file": ("reference.pdf", make_pdf(text="Unrelated reference page"), "application/pdf")},
    ))

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json() == {
        str(passage.id): {
            "status": "needs_review", "page": None, "text": None, "revision": passage.revision,
        },
    }
    with app.state.database.session_factory() as session:
        assert session.scalar(select(func.count()).select_from(AnalysisJob)) == 0


def test_direct_sources_require_complete_answer_and_local_context():
    from redacted_backend.api.reference import _source_words, _support_phrases

    phrases = _support_phrases("An Israeli spokesman", "the Egyptian front.", "the armored clashes")
    def supports(excerpt):
        words = " " + " ".join(_source_words(excerpt)) + " "
        return any(phrase in words for phrase in phrases)

    assert supports("On the Egyptian front, an Israeli spokesman spoke.")
    assert supports("An Is-\nraeli spokesman: the armored clashes continued.")
    assert not supports("An Israeli spokesman discussed a different incident.")
    assert not supports("An Egyptian spokesman: the armored clashes continued.")
    assert not _support_phrases("21", "October [REDACTED]", "[REDACTED] the meeting began")


def test_context_reviewer_must_quote_its_own_saved_excerpt():
    from redacted_backend.models.source_support import verified_quotes
    excerpts = ["The army briefed journalists about the clashes.", "Unrelated meeting."]
    matches = [
        {"excerpt": 0, "quote": "briefed journalists about the clashes"},
        {"excerpt": 1, "quote": "briefed journalists about the clashes"},
        {"excerpt": 1, "quote": "  "},
        {"excerpt": -1, "quote": "meeting"},
    ]
    assert verified_quotes(matches, excerpts) == {0}
