from pathlib import Path

import pymupdf
import pytest
import pytesseract

from redacted_backend.documents.extract import extract_visible_words
from redacted_backend.documents import reference_match
from redacted_backend.domain.passages import PassageRect


@pytest.mark.parametrize(
    ("covered", "status", "text"),
    [(False, "candidate", "21"), (True, "still_redacted", None)],
)
def test_matches_shifted_page_and_keeps_covered_text_hidden(
    tmp_path: Path, covered: bool, status: str, text: str | None,
) -> None:
    earlier = tmp_path / "earlier.pdf"
    later = tmp_path / "later.pdf"
    anchors = [
        (70, 80, "Archive records verified historical minutes"),
        (70, 180, "The council convened for treaty discussion"),
        (80, 320, "Contents described separate committee proceedings"),
        (160, 460, "Recorded findings remain available"),
    ]
    for path, shift, answer in [(earlier, 0, ""), (later, 36, "21")]:
        with pymupdf.open() as pdf:
            if answer:
                pdf.new_page().insert_text((50, 80), "Unrelated inserted cover page")
            page = pdf.new_page(width=600, height=800)
            for x, y, anchor in anchors:
                page.insert_text((x + shift, y + shift), anchor)
            page.insert_text((150 + shift, 240 + shift), "October")
            page.insert_text((258 + shift, 240 + shift), "2016")
            if answer:
                page.insert_text((209 + shift, 240 + shift), answer)
                if covered:
                    page.draw_rect(
                        pymupdf.Rect(201 + shift, 224 + shift, 238 + shift, 247 + shift),
                        fill=(0, 0, 0),
                    )
            pdf.save(path)

    words = extract_visible_words(earlier)[0].words
    match = reference_match.match_reference(
        later, words, [PassageRect(x=0.34, y=0.282, width=0.055, height=0.024)],
    )
    assert match.page == 2
    assert match.status == status
    assert match.text == text


def test_disjoint_targets_require_review_instead_of_combining_reference_text(tmp_path: Path) -> None:
    target = PassageRect(x=0.34, y=0.28, width=0.05, height=0.025)
    other = target.model_copy(update={"y": 0.46})
    match = reference_match.match_reference(tmp_path / "unused.pdf", [], [target, other])
    assert match.status == "needs_review"
    assert match.text is None


def _page(pdf):
    page = pdf.new_page(width=600, height=800)
    for y, text in [
        (75, "Archive records verified historical minutes"),
        (125, "Council convened for treaty discussion"),
        (195, "Members produced an official docket register"),
        (365, "Contents described separate committee proceedings"),
        (435, "Recorded findings remain available"),
        (510, "Reviewers stamped the surviving entries"),
    ]:
        page.insert_text((70, y), text)
    return page


@pytest.mark.parametrize("changed", ["swapped", "moved", "repeated"])
def test_requires_review_when_projected_position_cannot_identify_the_same_blank(
    tmp_path: Path, changed: str,
) -> None:
    earlier, later = tmp_path / "earlier.pdf", tmp_path / "later.pdf"
    rows = [
        ("Review team assigned", "Mara Vale", "to catalog shipping records"),
        ("Warehouse staff appointed", "Owen Pike", "to reconcile damaged crates"),
    ]
    if changed == "repeated":
        rows[1] = (rows[0][0], rows[1][1], rows[0][2])
    for path in (earlier, later):
        with pymupdf.open() as pdf:
            page = _page(pdf)
            for idx, (left, answer, right) in enumerate(rows):
                y = 245 + 65 * (1 - idx if path == later and changed == "swapped" else idx)
                shift = 97 if path == later and changed == "moved" and idx == 0 else 0
                page.insert_text((68 + shift, y), left)
                page.insert_text((317 + shift, y), right)
                if path == later:
                    page.insert_text((214 + shift, y), answer)
            pdf.save(path)
    rect = PassageRect(x=0.345, y=0.288, width=0.16, height=0.028)
    result = reference_match.match_reference(later, extract_visible_words(earlier)[0].words, [rect])
    assert result.status == "needs_review"
    assert result.text is None


def test_field_label_can_place_a_value_on_its_own_line(tmp_path: Path) -> None:
    earlier, later = tmp_path / "earlier.pdf", tmp_path / "later.pdf"
    for path in (earlier, later):
        with pymupdf.open() as pdf:
            page = _page(pdf)
            page.insert_text((160, 223), "Docket Number:")
            if path == later:
                page.insert_text((214, 245), "16-1182")
            pdf.save(path)
    rect = PassageRect(x=0.345, y=0.288, width=0.16, height=0.028)
    result = reference_match.match_reference(later, extract_visible_words(earlier)[0].words, [rect])
    assert result.status == "candidate"
    assert result.text == "16-1182"


@pytest.mark.parametrize("layer_value", ["16-1182", "16-11B2"])
def test_short_scanned_identifier_requires_the_printed_crop_to_confirm_the_text_layer(
    tmp_path: Path, monkeypatch, layer_value: str,
) -> None:
    earlier, later = tmp_path / "earlier.pdf", tmp_path / "later.pdf"
    with pymupdf.open() as pdf:
        page = _page(pdf)
        page.insert_text((160, 223), "Docket Number:")
        pdf.save(earlier)
        page.insert_text((214, 245), "16-1182")
        printed = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
        with pymupdf.open() as scanned:
            sheet = _page(scanned)
            sheet.insert_text((160, 223), "Docket Number:")
            sheet.insert_image(sheet.rect, pixmap=printed)
            sheet.insert_text((214, 245), layer_value, render_mode=3)
            scanned.save(later)

    def read_crop(image, **_kwargs):
        assert image.width < 500 and image.height < 200
        return "16 - 1182\n"

    monkeypatch.setattr(pytesseract, "image_to_string", read_crop)
    rect = PassageRect(x=0.345, y=0.288, width=0.16, height=0.028)
    result = reference_match.match_reference(later, extract_visible_words(earlier)[0].words, [rect])
    assert result.status == ("candidate" if layer_value == "16-1182" else "needs_review")
    assert result.text == ("16-1182" if layer_value == "16-1182" else None)
