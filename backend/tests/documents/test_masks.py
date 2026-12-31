from __future__ import annotations

import numpy as np
from redacted_backend.documents.layout import serialize_visible_document
from redacted_backend.documents.masks import discover_candidate_masks

from tests.documents.factories import discovery, mask, page, word


def test_covered_embedded_text_never_enters_transcript_or_provenance() -> None:
    words = [
        word("before", x=0.08, y=0.2),
        word("SECRET", x=0.35, y=0.2, width=0.12),
        word("after", x=0.7, y=0.2),
    ]
    target = mask(
        "target",
        x=0.3,
        y=0.18,
        width=0.25,
        height=0.08,
    )

    transcript = serialize_visible_document(
        [page(*words)],
        [discovery(1, target)],
        "target",
    )

    assert "SECRET" not in transcript.text
    assert "SECRET" not in [visible.text for visible in transcript.visible_words]
    assert transcript.text == "before [[TARGET]] after"


def test_discovers_a_high_contrast_black_rectangle() -> None:
    image = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    image[180:260, 300:600] = 0

    result = discover_candidate_masks(
        image,
        [
            word("before", x=0.1, y=0.2),
            word("after", x=0.7, y=0.2),
        ],
        page_number=1,
    )

    black_masks = [candidate for candidate in result.masks if candidate.kind == "black"]
    assert len(black_masks) == 1
    assert black_masks[0].rect.x == 0.3
    assert black_masks[0].rect.y == 0.18
    assert black_masks[0].rect.width == 0.3
    assert black_masks[0].rect.height == 0.08


def test_preserves_the_visible_gaps_inside_connected_multi_line_redactions() -> None:
    image = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    image[180:220, 600:900] = 0
    image[220:260, 120:900] = 0
    image[260:300, 120:400] = 0
    image[260:300, 520:820] = 0

    result = discover_candidate_masks(
        image,
        [
            word("visible", x=0.12, y=0.18),
            word("between", x=0.4, y=0.26),
            word("redactions", x=0.82, y=0.26),
        ],
        page_number=1,
    )

    black_rects = [
        candidate.rect.model_dump()
        for candidate in result.masks
        if candidate.kind == "black"
    ]
    assert black_rects == [
        {"x": 0.6, "y": 0.18, "width": 0.3, "height": 0.04},
        {"x": 0.12, "y": 0.22, "width": 0.78, "height": 0.04},
        {"x": 0.12, "y": 0.26, "width": 0.28, "height": 0.04},
        {"x": 0.52, "y": 0.26, "width": 0.3, "height": 0.04},
    ]


def test_plain_white_gap_on_one_line_is_never_confirmed_as_a_redaction() -> None:
    image = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    words = [
        word("before", x=0.1, y=0.2, width=0.08, line_id=1),
        word("after", x=0.65, y=0.2, width=0.06, line_id=1),
        word("nearby", x=0.1, y=0.3, width=0.07, line_id=2),
        word("words", x=0.2, y=0.3, width=0.05, line_id=2),
    ]

    result = discover_candidate_masks(image, words, page_number=1)

    white_masks = [candidate for candidate in result.masks if candidate.kind == "white"]
    assert len(white_masks) == 1
    assert white_masks[0].confirmed is False
    assert white_masks[0].rect.x >= 0.18
    assert white_masks[0].rect.x + white_masks[0].rect.width <= 0.65


def test_plain_white_gap_across_text_blocks_is_never_confirmed_as_a_redaction() -> None:
    image = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    words = [
        word("white", x=0.1, y=0.4, width=0.06, block_id=1, line_id=1),
        word("before", x=0.17, y=0.4, width=0.08, block_id=1, line_id=1),
        word("after", x=0.42, y=0.4, width=0.06, block_id=2, line_id=1),
        word("left", x=0.1, y=0.2, width=0.05, block_id=3, line_id=1),
        word("right", x=0.65, y=0.2, width=0.06, block_id=4, line_id=1),
        word("left-column", x=0.1, y=0.3, width=0.2, block_id=5, line_id=1),
        word("right-column", x=0.53, y=0.3, width=0.2, block_id=6, line_id=1),
    ]

    result = discover_candidate_masks(image, words, page_number=1)

    white_masks = [candidate for candidate in result.masks if candidate.kind == "white"]
    assert len(white_masks) == 1
    assert white_masks[0].confirmed is False
    assert white_masks[0].rect.x == 0.25
    assert white_masks[0].rect.x + white_masks[0].rect.width == 0.42


def test_white_pixels_over_an_embedded_word_are_treated_as_a_mask() -> None:
    image = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    image[205:215, 105:175] = 0
    image[205:215, 655:705] = 0
    words = [
        word("before", x=0.1, y=0.2, width=0.08, line_id=1),
        word("SECRET", x=0.3, y=0.2, width=0.1, line_id=1),
        word("after", x=0.65, y=0.2, width=0.06, line_id=1),
    ]

    result = discover_candidate_masks(image, words, page_number=1)

    assert any(
        candidate.kind == "white"
        and candidate.confirmed
        and candidate.rect.x <= 0.3
        and candidate.rect.x + candidate.rect.width >= 0.4
        for candidate in result.masks
    )


def test_sparse_blank_page_reports_uncertain_mask_coverage() -> None:
    image = np.full((1000, 1000, 3), 255, dtype=np.uint8)

    result = discover_candidate_masks(image, [], page_number=1)

    assert result.coverage_confident is False
    assert result.warnings == ["insufficient_visible_content"]


def test_unlabeled_form_fields_stay_out_of_predictions(monkeypatch):
    import cv2
    import redacted_backend.documents.masks as masks

    monkeypatch.setattr(masks.pytesseract, "image_to_data", lambda *a, **kw: {"text": []})
    gray = np.full((600, 450), 255, np.uint8)
    cv2.rectangle(gray, (30, 200), (300, 230), 110, 1)
    cv2.rectangle(gray, (30, 240), (300, 275), 110, 1)
    result = discover_candidate_masks(gray, [], page_number=3)
    assert not any(item.confirmed for item in result.masks)


def test_broken_outer_ring_of_a_seal_does_not_produce_black_bars():
    import cv2
    image = np.full((800, 600), 255, np.uint8)
    cv2.ellipse(image, (300, 400), (70, 70), 0, 8, 358, 0, 2)
    cv2.circle(image, (300, 400), 65, 0, -1)
    result = discover_candidate_masks(image, [], page_number=1)
    assert not any(item.confirmed for item in result.masks)


def test_nr_marks_only_the_outline_aligned_with_its_margin_label(monkeypatch):
    import cv2
    import redacted_backend.documents.masks as masks

    monkeypatch.setattr(masks, "_read_margin", lambda *_: {"text": []})
    gray = np.full((600, 450), 255, np.uint8)
    cv2.rectangle(gray, (30, 100), (320, 200), 100, 1)
    cv2.rectangle(gray, (30, 300), (320, 400), 100, 1)
    words = [word("NR", x=.92, y=.22), word("NR", x=.55, y=.56)]
    found = discover_candidate_masks(gray, words, page_number=1)
    targets = [m.rect for m in found.masks if m.confirmed]
    assert len(targets) == 1
    assert targets[0].y < .22 < targets[0].y + targets[0].height
