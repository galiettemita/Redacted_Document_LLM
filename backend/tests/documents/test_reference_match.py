from pathlib import Path

import pymupdf
import pytest
import pytesseract

from redacted_backend.documents.extract import extract_visible_words
from redacted_backend.documents import reference_match
from redacted_backend.documents.reference_registration import ReferenceRegistration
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


def test_small_box_can_be_located_by_its_surrounding_words(tmp_path: Path) -> None:
    earlier, later = tmp_path / "earlier.pdf", tmp_path / "later.pdf"
    for path in (earlier, later):
        with pymupdf.open() as pdf:
            page = _page(pdf)
            page.insert_text((90, 245), "Filing day")
            page.insert_text((176, 245), "was recorded")
            if path == later:
                page.insert_text((163, 245), "7", fontsize=10)
            pdf.save(path)
    rect = PassageRect(x=0.27, y=0.289, width=0.011, height=0.022)

    result = reference_match.match_reference(later, extract_visible_words(earlier)[0].words, [rect])

    assert result.status == "candidate"
    assert result.text == "7"


def test_visual_registration_matches_the_shifted_page_and_rejects_a_duplicate() -> None:
    box = PassageRect(x=0.26, y=0.287, width=0.08, height=0.03)
    with pymupdf.open() as earlier, pymupdf.open() as later:
        source = _page(earlier)
        source.insert_text((80, 245), "FILING DAY")
        source.insert_text((221, 245), "WAS RECORDED")
        source.draw_rect(pymupdf.Rect(156, 229.6, 204, 253.6), fill=(0, 0, 0))
        later.new_page().insert_text((60, 100), "Inserted cover page")
        target = later.new_page(width=650, height=850)
        target.show_pdf_page(pymupdf.Rect(25, 25, 625, 825), earlier, 0)
        match = ReferenceRegistration(later).identify(source, [box], [1, 2])

        assert match is not None
        assert match.page == 2
        assert match.project(box)[0] == pytest.approx(181 / 650, abs=0.005)
        assert match.corroborates(box)

        duplicate = later.new_page(width=650, height=850)
        duplicate.show_pdf_page(pymupdf.Rect(25, 25, 625, 825), earlier, 0)
        assert ReferenceRegistration(later).identify(source, [box], [1, 2, 3]) is None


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


@pytest.mark.parametrize(
    ("covered", "disjoint", "status", "answer"),
    [
        (False, False, "candidate", "Amber Creek"),
        (True, False, "partial", "Amber [Still redacted]"),
        (False, True, "needs_review", None),
    ],
)
def test_document_match_reads_only_the_aligned_spans(tmp_path, covered, disjoint, status, answer):
    from redacted_backend.documents.reference_document import ReferenceDocument

    earlier, later = tmp_path / "earlier.pdf", tmp_path / "later.pdf"
    first = PassageRect(x=0.28, y=0.284, width=0.09, height=0.027)
    second = PassageRect(
        x=0.28 if disjoint else first.x + first.width + 0.001,
        y=0.38 if disjoint else first.y, width=0.08, height=first.height,
    )
    for path in (earlier, later):
        with pymupdf.open() as pdf:
            page = _page(pdf)
            page.insert_text((70, 245), "The station was")
            page.insert_text((282, 245), "under our management")
            page.insert_text((240, 264), "Adjacent text excluded")
            for rect, word in ((first, "Amber"), (second, "Creek")):
                if path == later:
                    page.insert_text((rect.x * 600 + 6, rect.y * 800 + 17), word)
                if path == earlier or (covered and rect == second):
                    page.draw_rect(pymupdf.Rect(
                        rect.x * 600, rect.y * 800,
                        (rect.x + rect.width) * 600, (rect.y + rect.height) * 800,
                    ), fill=(0, 0, 0), color=None)
            pdf.save(path)
    with pymupdf.open(earlier) as source, pymupdf.open(later) as reference:
        [match] = ReferenceDocument(source, reference).match_page(1, [[first, second]])

    assert match.status == status
    assert match.text == answer


def test_crop_comparison_only_tolerates_extra_edge_ink_on_long_exact_answers():
    from redacted_backend.documents.reference_document import _crop_supports_layer

    assert _crop_supports_layer("1801-1812 and 1821-1829", "1801-1812 and 1821-1829 (F")
    assert _crop_supports_layer("50 U.S.C. §§ 1804(a)(6)(E) and 1823(a)(6)(E),",
                               "er 50 U.S.C. §§ 1804(a)(6)(E) and 1823(a)(6)(E), a")
    assert not _crop_supports_layer("50", "150")
    assert not _crop_supports_layer("1801-1812 and 1821-1829", "1801-1812 and 1821-1828")


def test_date_crop_requires_agreement_on_the_visible_digits(monkeypatch):
    import numpy as np

    from redacted_backend.documents.reference_document import _read_day

    crop = np.full((50, 50), 255, dtype=np.uint8)
    crop[8:42, 4:15] = 0
    crop[7:43, 34:44] = 0
    readings = iter(["", "2", "2", "2", "2", "", "", "1", "", "1", "1"])
    monkeypatch.setattr(pytesseract, "image_to_string", lambda *_args, **_kwargs: next(readings))
    assert _read_day(crop) == "21"

    readings = iter(["21", "2", "2", "2", "", "2", "7", "7", "7", "7", "7"])
    assert _read_day(crop) is None


def test_partial_reference_does_not_show_text_under_a_smaller_box(tmp_path):
    from redacted_backend.documents.reference_document import ReferenceDocument

    earlier, later = tmp_path / "earlier.pdf", tmp_path / "later.pdf"
    for path in (earlier, later):
        with pymupdf.open() as pdf:
            page = _page(pdf)
            page.insert_text((70, 245), "Route")
            page.insert_text((420, 245), "is on record")
            if path == earlier:
                page.draw_rect(pymupdf.Rect(158, 228, 386, 250), fill=(0, 0, 0), color=None)
            else:
                page.insert_text((164, 245), "Cedar")
                page.insert_text((238, 245), "44")
                page.draw_rect(pymupdf.Rect(235, 233, 253, 249), fill=(0, 0, 0), color=None)
            pdf.save(path)
    with pymupdf.open(earlier) as a, pymupdf.open(later) as b:
        [match] = ReferenceDocument(a, b).match_page(
            1, [[PassageRect(x=158 / 600, y=228 / 800, width=228 / 600, height=22 / 800)]],
        )
    assert match.status == "partial"
    assert match.text == "Cedar [Still redacted]"


def test_document_match_rejects_a_shifted_answer_between_different_words(tmp_path):
    from redacted_backend.documents.reference_document import ReferenceDocument

    original, later = tmp_path / "earlier.pdf", tmp_path / "later.pdf"
    with pymupdf.open() as earlier, pymupdf.open() as reference:
        source = _page(earlier)
        target = _page(reference)
        for page in (source, target):
            page.insert_text((151, 218), "Common nearby heading")
            page.insert_text((154, 267), "Common nearby sentence")
        source.insert_text((70, 245), "The review passed")
        source.insert_text((260, 245), "with supporting records")
        source.draw_rect(pymupdf.Rect(170, 228, 247, 250), fill=(0, 0, 0), color=None)
        target.insert_text((70, 245), "Voucher list entry")
        target.insert_text((184, 245), "Row 27")
        target.insert_text((260, 245), "enumerated by folder")
        earlier.save(original)
        reference.save(later)
        [match] = ReferenceDocument(earlier, reference).match_page(
            1, [[PassageRect(x=170 / 600, y=228 / 800, width=77 / 600, height=22 / 800)]],
        )
    assert match.status == "needs_review"
    assert match.text is None


@pytest.mark.parametrize(("readings", "expected"), [
    (["12 crates", "1erates", "12 crates"], "12 crates"),
    (["A", "A"], "A"),
    (["7", "7"], "7"),
    (["An Is-", "An Is-_"], "An Is-"),
    (["I", "1", "l"], None),
    (["-", "-"], None),
])
def test_raster_only_answer_requires_corroborated_letters_or_digits(monkeypatch, readings, expected):
    from redacted_backend.documents.reference_document import _read_scan

    responses = iter(readings)
    monkeypatch.setattr(pytesseract, "image_to_string", lambda *_args, **_kwargs: next(responses))
    with pymupdf.open() as pdf:
        page = _page(pdf)
        page.insert_text((164, 245), readings[0])
        assert _read_scan(page, (0.25, 0.283, 0.42, 0.319), [], "", False) == expected
