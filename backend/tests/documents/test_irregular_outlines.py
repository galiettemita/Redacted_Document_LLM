import cv2
import numpy as np
import pytest
from redacted_backend.documents import masks
from redacted_backend.documents.detection import group_detected_passages

from tests.documents.factories import page, word


def _passages(gray, words):
    result = masks.discover_candidate_masks(gray, words, page_number=4)
    return group_detected_passages([page(*words, page_number=4)], [result]).passages


def _contains(passage, x, y):
    return any(
        rect.x <= x <= rect.x + rect.width and rect.y <= y <= rect.y + rect.height
        for rect in passage.rects
    )


@pytest.fixture(autouse=True)
def offline_ocr(monkeypatch):
    monkeypatch.setattr(masks, "_read_margin", lambda *_: {"text": []})


@pytest.mark.parametrize("size", [(520, 800), (1100, 670)])
@pytest.mark.parametrize("mirror", [False, True])
def test_interrupted_outline_in_two_orientations_and_page_sizes(size, mirror):
    width, height = size
    gray = np.full((height, width), 255, np.uint8)
    left, right = int(0.20 * width), int(0.77 * width)
    top, bottom = int(0.22 * height), int(0.67 * height)
    cv2.rectangle(gray, (left, top), (right, bottom), 135, 1)
    gray[
        top - 1 : top + int(0.022 * height), right - int(0.055 * width) : right + 2
    ] = 255
    # A separate page rule runs just outside the rectangle.
    gray[:, int(0.82 * width)] = 0
    if mirror:
        gray = np.fliplr(gray).copy()
    x = 0.12 if mirror else 0.88
    found = _passages(gray, [word("NR", x=x, y=0.225)])
    assert len(found) == 1
    (rect,) = found[0].rects
    assert rect.width == pytest.approx(0.57, abs=0.012)
    assert rect.height == pytest.approx(0.45, abs=0.012)
    assert _contains(found[0], 0.5, 0.45)
    assert not _contains(found[0], 0.20 if mirror else 0.80, 0.45)


@pytest.mark.parametrize("offset", [0.12, 0.39])
def test_faint_step_stays_one_passage_and_keeps_the_cutout_clear(offset):
    width, height = 700, 850
    gray = np.full((height, width), 255, np.uint8)
    points = np.array(
        [[0.17, 0], [0.79, 0], [0.79, 0.06], [0.46, 0.06], [0.46, 0.12], [0.17, 0.12]]
    )
    points[:, 1] += offset
    cv2.polylines(
        gray, [np.rint(points * [width, height]).astype(np.int32)], True, 246, 1
    )
    found = _passages(gray, [word("(b)(3)", x=0.81, y=offset + 0.01)])
    assert len(found) == 1
    assert _contains(found[0], 0.70, offset + 0.03)
    assert _contains(found[0], 0.26, offset + 0.09)
    assert not _contains(found[0], 0.70, offset + 0.09)


def test_unmarked_aligned_cells_and_two_floating_rules_are_not_passages():
    gray = np.full((600, 800), 255, np.uint8)
    for y in (80, 140, 200):
        cv2.rectangle(gray, (90, y), (310, y + 45), 246, 1)
    for y in (360, 460):
        cv2.line(gray, (120, y), (650, y), 120, 1)
    assert _passages(gray, [word("(b)(6)", x=0.91, y=0.62)]) == []


def test_touching_boxes_with_a_shared_side_stay_individually_selectable():
    gray = np.full((700, 850), 255, np.uint8)
    for upper, lower in [(110, 200), (200, 330)]:
        cv2.rectangle(gray, (220, upper), (585, lower), 245, 1)
    words = [word("(b)(6)", x=0.705, y=y / 700) for y in (133, 260)]
    found = _passages(gray, words)
    assert len(found) == 2
    assert sum(_contains(p, 0.45, 0.22) for p in found) == 1
    assert sum(_contains(p, 0.45, 0.38) for p in found) == 1
    assert not any(_contains(p, 0.45, 0.22) and _contains(p, 0.45, 0.38) for p in found)


def test_forked_outline_preserves_both_arms_and_visible_center():
    gray = np.full((600, 800), 255, np.uint8)
    polygon = np.array(
        [
            (120, 170),
            (190, 170),
            (190, 240),
            (520, 240),
            (520, 150),
            (610, 150),
            (610, 290),
            (120, 290),
        ],
        np.int32,
    )
    cv2.polylines(gray, [polygon], True, 130, 1)
    found = _passages(gray, [word("(b)(6)", x=0.88, y=0.32)])
    assert len(found) == 1
    assert all(
        _contains(found[0], x, y) for x, y in [(0.20, 0.32), (0.70, 0.32), (0.43, 0.45)]
    )
    assert not _contains(found[0], 0.43, 0.32)


def test_same_page_stamp_recovers_a_second_box_without_readable_pdf_text():
    gray = np.full((800, 700), 255, np.uint8)
    for y in (140, 490):
        cv2.rectangle(gray, (120, y), (470, y + 70), 133, 1)
        cv2.putText(gray, "(b)(6)", (600, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 0, 2)
    words = [word("(b)(6)", x=598 / 700, y=145 / 800, width=64 / 700, height=24 / 800)]
    found = _passages(gray, words)
    assert len(found) == 2
    assert any(_contains(p, 0.4, 0.66) for p in found)


@pytest.mark.parametrize("vector_overlay", [False, True])
def test_displaced_invisible_scan_text_and_painted_over_text(tmp_path, vector_overlay):
    from io import BytesIO

    import pymupdf
    from PIL import Image
    from redacted_backend.documents.detection import detect_passages

    pdf = tmp_path / "example.pdf"
    gray = np.full((600, 800), 255, np.uint8)
    draw = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(gray, "alpha", (100, 125), draw, 0.8, 0, 2)
    cv2.putText(gray, "omega", (540, 125), draw, 0.8, 0, 2)
    data = BytesIO()
    Image.fromarray(gray).save(data, format="PNG")
    with pymupdf.open() as document:
        pg = document.new_page(width=800, height=600)
        pg.insert_image(pg.rect, stream=data.getvalue())
        for x, text in [(100, "alpha"), (300, "between"), (540, "omega")]:
            pg.insert_text(
                (x, 125), text, fontsize=18, render_mode=0 if vector_overlay else 3
            )
        # Additional invisible entries keep this test on the embedded-text path.
        for i in range(20):
            pg.insert_text((120, 200 + i * 15), "alpha", render_mode=3)
        if vector_overlay:
            pg.draw_rect(pymupdf.Rect(295, 103, 397, 134), color=None, fill=(1, 1, 1))
        document.save(pdf)
    passages = detect_passages(pdf).passages
    hits = [p for p in passages if _contains(p, 0.40, 0.195)]
    assert bool(hits) == vector_overlay
