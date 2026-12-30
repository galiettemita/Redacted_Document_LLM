import importlib.util
from pathlib import Path

import cv2
import numpy as np

path = Path(__file__).resolve().parents[3] / "scripts/audit_reference_overlay.py"
spec = importlib.util.spec_from_file_location("reference_overlay_audit", path)
overlay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(overlay)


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
