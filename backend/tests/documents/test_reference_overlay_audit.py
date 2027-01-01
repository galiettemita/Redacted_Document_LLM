import cv2
import numpy as np
from redacted_backend.documents import reference_overlay as overlay

def test_contour_follows_stepped_black_shape_and_separate_lines():
    gray = np.full((90, 180), 255, np.uint8)
    gray[8:24, 12:115] = 0
    gray[24:38, 12:50] = 0
    gray[55:74, 85:165] = 0
    mask = np.zeros_like(gray)
    contours = overlay.trace_mask(gray)
    cv2.drawContours(mask, contours, -1, 255, -1)
    assert len(contours) == 2
    assert mask[18, 90] and mask[30, 25] and mask[62, 92]
    assert not mask[30, 90] and not mask[48, 95]


def test_blank_region_does_not_produce_a_contour():
    assert not overlay.trace_mask(np.full((32, 64), 255, np.uint8))


def test_overlay_fallback_preserves_local_results_and_abstentions(monkeypatch):
    from types import SimpleNamespace
    from redacted_backend.documents.reference_match import ReferenceMatch
    from redacted_backend.domain.passages import PassageRect

    image = np.full((100, 200), 255, np.uint8)
    image[20:40, 20:80] = 0
    registration = SimpleNamespace(original=image, reference=image, page=3,
                                   transform=np.array([[1., 0., 0.], [0., 1., 0.]]))
    rect = PassageRect(x=.1, y=.2, width=.3, height=.2)
    results = [ReferenceMatch(status="candidate", text="Existing"),
               ReferenceMatch(status="needs_review"), ReferenceMatch(status="needs_review")]
    monkeypatch.setattr(overlay, "grayscale", lambda page: image)
    def read(_, crops, budget):
        assert [key for key, _ in crops] == ["1", "2"]
        return {"1": {"status": "readable", "text": "742"},
                "2": {"status": "unclear", "text": "ignore"}}, 0
    monkeypatch.setattr(overlay, "read_batch", read)
    overlay.recover_overlays(None, None, None, None, registration, [[rect]] * 3, results)
    assert [r.text for r in results] == ["Existing", "742", None]
    assert results[1].status == "model_candidate"
    assert results[1].page == 3


def test_second_alignment_requires_shared_ink_in_the_page_body():
    from redacted_backend.documents.reference_registration import RegisteredPage

    page = np.full((600, 400), 255, np.uint8)
    cv2.putText(page, "STANDARD HEADER", (25, 40), 0, .8, 0, 2)
    reference = page.copy()
    cv2.putText(page, "Changed text", (55, 240), 0, .8, 0, 2)
    def registration():
        return RegisteredPage(1, np.eye(2, 3), page, reference, np.full_like(page, 255))
    assert not registration().has_distributed_body_evidence()
    for y in [210, 360]:
        for sheet in (page, reference):
            cv2.putText(sheet, "The visible reference words", (60, y), 0, .65, 0, 2)
    assert registration().has_distributed_body_evidence()


def test_large_block_accepts_shifted_body_print_but_rejects_blank_and_header_only():
    from redacted_backend.documents.reference_registration import RegisteredPage
    from redacted_backend.domain.passages import PassageRect

    page = np.full((1000, 1100), 255, np.uint8)
    cv2.putText(page, "A repeated header", (115, 90), 0, .8, 0, 2)
    header_only = page.copy()
    for y in range(575, 690, 16):
        cv2.putText(page, "Records retained following the visit to the city. " * 3,
                    (90, y), 0, .52, 0, 1)
    rect = PassageRect(x=.08, y=.18, width=.84, height=.39)
    visible = np.full_like(page, 255)
    def matches(reference):
        return RegisteredPage(1, np.eye(2, 3), page, reference, visible).matches_block_neighbor(rect)
    assert matches(np.roll(page, 3, axis=1))
    assert not matches(header_only)
    visible[:] = 0
    assert not matches(page)


def test_multiline_readings_require_agreement_on_every_line():
    from redacted_backend.documents.reference_document import _consensus_lines

    assert _consensus_lines("Same\nParis", "Sarne\nParis", "Same\nParls") == "Same\nParis"
    assert _consensus_lines("Same\nParis", "Same\nRome", "Same\nLima") is None
    assert _consensus_lines("Same\nParis", "Same", "Same\nParis") is None
