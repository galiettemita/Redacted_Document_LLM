"""Replay hand-checked CIB crops from two independent archival scan sets."""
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


SECOND_CASES = [
    ("1961-07-08-C06224697.pdf", 3, "present", (0.456129032, 0.278712871, 0.078064516, 0.017326733)),
    ("1961-07-14-C06224738.pdf", 2, "year", (0.598064516, 0.714638971, 0.047096774, 0.014342235)),
    ("1961-07-25-C06224740.pdf", 2, "arrived", (0.678064516, 0.527020327, 0.077419355, 0.014377789)),
    ("1961-07-28-C06224742.pdf", 2, "certain", (0.238709677, 0.332339791, 0.073548387, 0.014406359)),
    ("1961-08-04-C06224743.pdf", 2, "that", (0.448387097, 0.480673935, 0.041290323, 0.014370664)),
    ("1961-08-05-C06224744.pdf", 2, "they", (0.399354839, 0.412115194, 0.043870968, 0.017874876)),
    ("1962-05-26-C06498248.pdf", 2, "number", (0.483225806, 0.336462451, 0.07483871, 0.014328063)),
    ("1962-06-09-C06232680.pdf", 17, "Secretary", (0.3, 0.467353952, 0.072903226, 0.015218459)),
    ("1962-06-16-C06232686.pdf", 14, "Secretary", (0.301935484, 0.466863034, 0.072903226, 0.015709377)),
    ("1973-10-10-51112a4a993247d4d8394448.pdf", 3, "leaders", (0.354193548, 0.311122244, 0.078064516, 0.013026052)),
]


def append_scan(doc, image):
    height, width = image.shape
    page = doc.new_page(width=width / 2, height=height / 2)
    page.insert_image(page.rect, stream=cv2.imencode(".png", image)[1].tobytes())


@pytest.mark.parametrize("index", range(len(CASES)))
@pytest.mark.parametrize("cases, env_name", [
    (CASES, "CIB_SCAN_AUDIT_DIR"),
    (SECOND_CASES, "CIB_SECOND_SCAN_AUDIT_DIR"),
], ids=["original", "second"])
def test_ground_truth_on_archival_scan(index, cases, env_name):
    directory = os.getenv(env_name)
    if not directory:
        pytest.skip(f"set {env_name} to the ten archived bulletin PDFs")
    name, page_number, expected, bounds = cases[index]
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
    repeated_label = shifted.copy()
    repeated_label[:, :465] = np.minimum(shifted[:, :465], np.roll(shifted[:, :465], -21, axis=0))
    assert fit(repeated_label) is None
    for sheet in (src, repeated_label):
        cv2.putText(sheet, "Issue 17", (90, 30), 0, .65, 0, 2)
        cv2.putText(sheet, "Bulletin folio 7", (90, 480), 0, .65, 0, 2)
    aligned = fit(repeated_label)
    assert aligned is not None
    assert np.allclose(aligned.transform[:, 2], [9, 5])
    other_issue = repeated_label.copy()
    other_issue[:50] = 255
    cv2.putText(other_issue, "Other issue", (140, 30), 0, .65, 0, 2)
    assert fit(other_issue) is None
    duplicate = repeated_label.copy()
    duplicate[:, 540:] = np.minimum(shifted[:, 540:], np.roll(shifted[:, 540:], -21, axis=0))
    assert fit(duplicate) is None
    shifted[:,540:] = 255
    assert fit(shifted) is None
