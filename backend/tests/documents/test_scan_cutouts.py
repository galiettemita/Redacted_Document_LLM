from unittest.mock import patch

import cv2
import numpy as np
import pytest

from redacted_backend.documents.masks import discover_candidate_masks
from tests.documents.factories import word


def targets(gray, words=()):
    with patch(
        "redacted_backend.documents.masks._read_margin", return_value={"text": []}
    ):
        result = discover_candidate_masks(gray, list(words), page_number=2)
    return [m for m in result.masks if m.confirmed]


def count_at(masks, x, y):
    return sum(
        m.rect.x <= x <= m.rect.x + m.rect.width
        and m.rect.y <= y <= m.rect.y + m.rect.height
        for m in masks
    )


@pytest.mark.parametrize("width,height,dx", [(800, 950, 0), (1050, 820, 87)])
def test_release_stamp_and_scan_frame_support_a_distant_faint_outline(
    width, height, dx
):
    gray = np.full((height, width), 255, np.uint8)
    cv2.rectangle(gray, (25, 20), (width - 24, height - 20), 0, 6)
    cv2.rectangle(gray, (85 + dx, 160), (450 + dx, 250), 231, 1)
    words = [
        word("Approved", x=0.1, y=0.02),
        word("for", x=0.20, y=0.02),
        word("release", x=0.25, y=0.02),
    ]
    masks = targets(gray, words)
    assert count_at(masks, (220 + dx) / width, 200 / height) == 1
    assert count_at(masks, (220 + dx) / width, 315 / height) == 0
    assert count_at(masks, 25 / width, 0.5) == 0


@pytest.mark.parametrize(("box_width", "expected"), [(120, 1), (100, 1), (99, 0)])
def test_unlabeled_release_box_aspect_ratio(box_width, expected):
    gray = np.full((800, 640), 255, np.uint8)
    cv2.rectangle(gray, (18, 12), (622, 788), 0, 6)
    cv2.rectangle(gray, (100, 145), (100 + box_width, 245), 140, 1)
    masks = targets(gray, [word("Approved for release", x=0.1, y=0.05)])
    assert count_at(masks, 150 / 640, 195 / 800) == expected


@pytest.mark.parametrize(("footer", "expected"), [("Approved for Release", 1), ("Page 2", 0)])
def test_unframed_square_with_truncated_second_release_stamp(footer, expected):
    gray = np.full((800, 640), 255, np.uint8)
    cv2.rectangle(gray, (100, 145), (320, 365), 140, 1)
    words = [word("Approved for Releas", x=0.2, y=0.05), word(footer, x=0.2, y=0.95)]
    assert count_at(targets(gray, words), 210 / 640, 255 / 800) == expected


def test_blank_cells_in_a_released_scanned_table_are_excluded():
    gray = np.full((800, 640), 255, np.uint8)
    cv2.rectangle(gray, (18, 12), (622, 788), 0, 6)
    for y in [145, 192, 239]:
        cv2.line(gray, (100, y), (520, y), 100, 1)
    for x in [100, 310, 520]:
        cv2.line(gray, (x, 145), (x, 239), 100, 1)
    words = [word("Approved for release", x=0.1, y=0.05)]
    masks = targets(gray, words)
    for y in [165, 215]:
        for x in [250, 410]:
            assert count_at(masks, x / 640, y / 800) == 0


def test_textured_blackout_touching_a_closed_scan_frame_remains_selectable():
    rng = np.random.default_rng(2026)
    gray = np.full((800, 600), 255, np.uint8)
    cv2.rectangle(gray, (20, 24), (580, 775), 0, 10)
    patch = gray[300:375, 20:280]
    patch[:] = np.where(rng.random(patch.shape) < 0.07, 255, 0)
    gray[540:579, 340:470] = 0
    masks = targets(gray)
    for x, y in [(120, 335), (410, 550)]:
        assert count_at(masks, x / 600, y / 800) == 1
    for x, y in [(20, 240), (580, 350), (300, 500)]:
        assert count_at(masks, x / 600, y / 800) == 0


def test_map_arrow_is_not_a_black_mask():
    gray = np.full((700, 650), 255, np.uint8)
    cv2.fillPoly(
        gray,
        [
            np.array(
                [
                    [85, 330],
                    [180, 330],
                    [180, 315],
                    [264, 350],
                    [180, 386],
                    [180, 369],
                    [85, 369],
                ]
            )
        ],
        0,
    )
    gray[480:510, 260:485] = 0
    masks = targets(gray)
    assert count_at(masks, 220 / 650, 350 / 700) == 0
    assert count_at(masks, 310 / 650, 495 / 700) == 1
