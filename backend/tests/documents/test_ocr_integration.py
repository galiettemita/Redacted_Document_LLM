from __future__ import annotations

import shutil
from io import BytesIO
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from redacted_backend.documents.extract import OcrWord, extract_visible_words


def test_uses_injected_ocr_when_a_page_has_no_usable_text_layer(tmp_path: Path) -> None:
    pdf_path = tmp_path / "image-only.pdf"
    document = pymupdf.open()
    document.new_page()
    document.save(pdf_path)
    document.close()

    def fake_ocr(_image):
        return [
            OcrWord(
                text="VISIBLE",
                left=100,
                top=100,
                width=120,
                height=30,
                confidence=0.99,
            )
        ]

    pages = extract_visible_words(pdf_path, _ocr_engine=fake_ocr)

    assert pages[0].extraction_source == "ocr"
    assert [word.text for word in pages[0].words] == ["VISIBLE"]


@pytest.mark.parametrize(("full_page_scan", "ocr_succeeds"), [
    (False, True),
    (True, True),
    (True, False),
])
def test_sparse_overlay_on_a_scan_uses_ocr_when_it_recovers_more_text(
    tmp_path: Path, full_page_scan: bool, ocr_succeeds: bool,
) -> None:
    pdf_path = tmp_path / "sparse-overlay.pdf"
    with pymupdf.open() as document:
        pdf_page = document.new_page()
        if full_page_scan:
            raster = BytesIO()
            Image.new("L", (50, 50), 255).save(raster, format="PNG")
            pdf_page.insert_image(pdf_page.rect, stream=raster.getvalue(), keep_proportion=False)
        pdf_page.insert_text((60, 50), "Filed case number 123")
        document.save(pdf_path)

    calls = []

    def fake_ocr(image):
        calls.append(image.size)
        tokens = ["Visible", "memorandum", "dated", "August", "2,", "2017"]
        return [
            OcrWord(token, 100 + index * 75, 260, 50, 20, 0.99)
            for index, token in enumerate(tokens)
        ] if ocr_succeeds else []

    result = extract_visible_words(pdf_path, _ocr_engine=fake_ocr)[0]

    assert bool(calls) is full_page_scan
    if full_page_scan and ocr_succeeds:
        assert result.extraction_source == "ocr"
        assert result.words[-1].text == "2017"
    else:
        assert result.extraction_source == "embedded"
        assert result.words[-1].text == "123"


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract not installed")
def test_real_tesseract_reads_the_public_scanned_fixture() -> None:
    fixture = (
        Path(__file__).parents[1] / "fixtures" / "pdfs" / "scanned-visible-layout.pdf"
    )

    pages = extract_visible_words(fixture)

    visible_text = " ".join(word.text for word in pages[0].words).upper()
    assert pages[0].extraction_source == "ocr"
    assert "VISIBLE" in visible_text
    assert "BULLETIN" in visible_text


def test_partially_visible_word_is_clipped_to_page(monkeypatch):
    from redacted_backend.documents.extract import _embedded_words

    with pymupdf.open() as document:
        page = document.new_page(width=100, height=100)
        monkeypatch.setattr(pymupdf.Page, "get_text", lambda *args, **kwargs: [
            (20, 90, 40, 108, "edge", 0, 0, 0),
            (20, 105, 40, 120, "outside", 0, 1, 0),
        ])
        words = _embedded_words(page, 1)
    assert [word.text for word in words] == ["edge"]
    assert words[0].rect.y + words[0].rect.height == 1
