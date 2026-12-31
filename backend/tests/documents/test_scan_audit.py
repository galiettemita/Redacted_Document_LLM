"""Repeat the visual audit when the local, public scan sample is available."""

import csv
import hashlib
import os
import shutil
from pathlib import Path

import pytest
from redacted_backend.documents.detection import detect_passages

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
with (FIXTURES / "scan-audit.csv").open() as audit_file:
    CHECKS = list(csv.DictReader(audit_file))


@pytest.fixture(scope="module")
def scans():
    folder = os.environ.get("REDACTED_SCAN_AUDIT_DIR")
    paths = (
        Path(folder).glob("*.pdf") if folder else (FIXTURES / "pdfs").glob("cib-*.pdf")
    )
    return {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in paths}


@pytest.mark.parametrize("release", sorted({row["release"] for row in CHECKS}))
def test_scan_matches_visual_marks(release, scans):
    checks = [row for row in CHECKS if row["release"] == release]
    pdf = scans.get(checks[0]["sha256"])
    if pdf is None and not os.environ.get("REDACTED_SCAN_AUDIT_DIR"):
        pytest.skip("additional scan sample is optional")
    assert pdf is not None, f"Missing audited PDF for {release}"
    if not shutil.which("tesseract"):
        pytest.skip("the scan audit exercises production OCR")
    result = detect_passages(pdf)
    for row in checks:
        points = [tuple(map(float, pair.split())) for pair in row["points"].split(";")]

        def covers(passage, points):
            return all(
                any(
                    rect.x <= x <= rect.x + rect.width
                    and rect.y <= y <= rect.y + rect.height
                    for rect in passage.rects
                )
                for x, y in points
            )

        hits = sum(
            covers(p, points)
            for p in result.passages
            if p.page_number == int(row["page"])
        )
        assert hits == int(row["expected"]), (
            release,
            row["page"],
            row["feature"],
            hits,
        )
