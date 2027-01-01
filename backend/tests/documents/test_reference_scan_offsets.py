"""Replay hand-checked CIB crops using the ten original scans in CIB_SCAN_AUDIT_DIR."""
import os
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from redacted_backend.documents.reference_document import ReferenceDocument
from redacted_backend.documents.reference_registration import RegisteredPage
from redacted_backend.domain.passages import PassageRect


CASES = [
    ("1964-06-29-0000839321.pdf", 4, "garrison", (0.478709677, 0.266201396, 0.084516129, 0.016450648)),
    ("1973-01-30-00122628.pdf", 3, "notably", (0.618064516, 0.59273993, 0.084516129, 0.016409746)),
    ("1973-02-17-0005758211.pdf", 2, "eing", (0.409032258, 0.580259222, 0.044516129, 0.012462612)),
    ("1973-10-06-51112a4a993247d4d8394437.pdf", 3, "bracing", (0.365806452, 0.351202405, 0.07483871, 0.01503006)),
    ("1973-10-09-51112a4a993247d4d8394442.pdf", 4, "shares", (0.403870968, 0.329659319, 0.065806452, 0.013026052)),
    ("1973-10-11-51112a4a993247d4d839441a.pdf", 5, "that", (0.303225806, 0.26753507, 0.049677419, 0.014028056)),
    ("1973-10-13-51112a4a993247d4d83943f1.pdf", 7, "Warsaw", (0.636774194, 0.499498998, 0.065806452, 0.012024048)),
    ("1973-10-16-51112a4a993247d4d8394453.pdf", 5, "continue", (0.513548387, 0.427354709, 0.08516129, 0.01252505)),
    ("1973-10-20-51112a4a993247d4d839442c.pdf", 5, "occupied", (0.287741935, 0.327154309, 0.059354839, 0.012024048)),
    ("1973-10-23-51112a4a993247d4d839442b.pdf", 5, "confidence", (0.350967742, 0.427354709, 0.10516129, 0.013026052)),
]


def append_scan(doc, image):
    height, width = image.shape
    page = doc.new_page(width=width / 2, height=height / 2)
    page.insert_image(page.rect, stream=cv2.imencode(".png", image)[1].tobytes())


@pytest.mark.parametrize("index", range(len(CASES)))
def test_ground_truth_on_archival_scan(index):
    directory = os.getenv("CIB_SCAN_AUDIT_DIR")
    if not directory:
        pytest.skip("set CIB_SCAN_AUDIT_DIR to the ten archived bulletin PDFs")
    name, page_number, expected, bounds = CASES[index]
    with pymupdf.open(Path(directory) / name) as document:
        page = document[page_number - 1]
        scale = 1550 / page.rect.width
        pixels = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY)
    original = np.frombuffer(pixels.samples, np.uint8).reshape(pixels.height, pixels.width)
    h, w = original.shape
    x, y, width, height = np.rint(np.array(bounds) * [w, h, w, h]).astype(int)
    source = original.copy()
    source[y:y+height, x:x+width] = 0 if index % 2 else 255
    if index % 2 == 0:
        cv2.rectangle(source, (x, y), (x+width-1, y+height-1), 0, 1)
    reference = original.copy()
    if index >= 4:
        band = reference[max(0,y-75):min(h,y+height+75)]
        dx = (19, -23, 12)[index % 3]
        dy = (8, -7, 10)[index % 3]
        band[:] = cv2.warpAffine(band, np.float32([[1, 0, dx], [0, 1, dy]]),
                                 (w, len(band)), borderValue=255)
    angle = (0, .75, -.6, .3)[index % 4]
    transform = cv2.getRotationMatrix2D((w/2, h/2), angle, 1+.012*(index % 3))
    transform[:, 2] += (6, -5)
    reference = cv2.warpAffine(reference, transform, (w, h), borderValue=255)
    with pymupdf.open() as redacted, pymupdf.open() as released:
        append_scan(redacted, source)
        if index % 2:
            append_scan(released, np.full_like(source, 255))
        append_scan(released, reference)
        rect = PassageRect(x=bounds[0], y=bounds[1], width=bounds[2], height=bounds[3])
        result, = ReferenceDocument(redacted, released).match_page(1, [[rect]])
    assert result.status == "candidate"
    assert result.page == 1 + index % 2
    assert result.text == expected


def test_local_alignment_requires_two_unambiguous_neighbors():
    src = np.full((500, 1000), 255, np.uint8)
    cv2.putText(src, "left print", (380, 256), 0, .49, 0, 1)
    cv2.putText(src, "right print", (545, 256), 0, .49, 0, 1)
    rect = PassageRect(x=.465, y=.476, width=.075, height=.042)
    def fit(reference):
        return RegisteredPage(1, np.eye(2, 3), src, reference, np.full_like(src, 255)).align_scan_line(rect)
    shifted = np.roll(src, (5, 9), axis=(0, 1))
    aligned = fit(shifted)
    assert aligned is not None
    assert np.allclose(aligned.transform[:, 2], [9, 5])
    conflict = shifted.copy()
    conflict[:, 540:] = np.roll(conflict[:, 540:], -9, axis=0)
    assert fit(conflict) is None
    duplicate = np.minimum(shifted, np.roll(shifted, -21, axis=0))
    assert fit(duplicate) is None
    shifted[:,540:] = 255
    assert fit(shifted) is None
