from pathlib import Path

import pymupdf
import pytest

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
