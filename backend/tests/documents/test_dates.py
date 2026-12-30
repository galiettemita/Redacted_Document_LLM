from __future__ import annotations

from datetime import date

import pytest

from redacted_backend.documents.dates import (
    VisibleDateDetectionError,
    detect_visible_document_date,
)
from redacted_backend.domain.visible_examples import PageWord
from tests.documents.factories import discovery, mask, page, word


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (["DATE:", "1945-05-08"], date(1945, 5, 8)),
        (["FEBRUARY", "19,", "1953"], date(1953, 2, 19)),
        (["19", "February", "1953"], date(1953, 2, 19)),
        (["19", "Feb.", "1953"], date(1953, 2, 19)),
    ],
)
def test_detects_supported_visible_header_dates(
    tokens: list[str],
    expected: date,
) -> None:
    words = [
        word(token, x=0.08 + index * 0.12, y=0.08, block_id=1, line_id=1)
        for index, token in enumerate(tokens)
    ]

    evidence = detect_visible_document_date(
        [page(*words)],
        [discovery(1)],
    )

    assert evidence.value == expected
    assert evidence.page_number == 1
    assert evidence.line_text == " ".join(tokens)
    assert [item.text for item in evidence.words] == tokens
    assert evidence.parser_version == "visible-date-v1"


def test_accepts_date_words_extracted_by_ocr() -> None:
    words = [
        PageWord.model_validate(
            word("March", x=0.08, y=0.09, block_id=1, line_id=1).model_dump()
            | {"source": "ocr", "confidence": 0.91}
        ),
        PageWord.model_validate(
            word("4,", x=0.18, y=0.09, block_id=1, line_id=1).model_dump()
            | {"source": "ocr", "confidence": 0.88}
        ),
        PageWord.model_validate(
            word("1961", x=0.24, y=0.09, block_id=1, line_id=1).model_dump()
            | {"source": "ocr", "confidence": 0.93}
        ),
    ]

    evidence = detect_visible_document_date([page(*words)], [discovery(1)])

    assert evidence.value == date(1961, 3, 4)
    assert {item.source.value for item in evidence.words} == {"ocr"}


@pytest.mark.parametrize(
    ("tokens", "value"),
    [
        (("DEC", "0", "5", "2019"), date(2019, 12, 5)),
        (("JUN", "2", "3", "2020"), date(2020, 6, 23)),
    ],
)
def test_reads_split_day_digits_in_a_court_filing_stamp(
    tokens: tuple[str, ...], value: date,
) -> None:
    words = [
        word(token, x=x, width=width, y=0.09, block_id=1, line_id=1)
        for token, x, width in zip(tokens, (0.77, 0.81, 0.825, 0.845), (0.032, 0.014, 0.014, 0.033))
    ]

    evidence = detect_visible_document_date([page(*words)], [discovery(1)])

    assert evidence.value == value
    assert evidence.line_text == " ".join(tokens)
    assert tuple(item.text for item in evidence.words) == tokens


def test_does_not_join_day_digits_from_separate_fields() -> None:
    words = [
        word(token, x=x, width=width, y=0.09, block_id=1, line_id=1)
        for token, x, width in zip(
            ("DEC", "0", "5", "2019"), (0.72, 0.76, 0.81, 0.845), (0.032, 0.014, 0.014, 0.033)
        )
    ]

    with pytest.raises(VisibleDateDetectionError) as error:
        detect_visible_document_date([page(*words)], [discovery(1)])

    assert error.value.code == "visible_date_not_found"


def test_accepts_a_slightly_lower_confidence_numeric_day_in_a_clear_ocr_date() -> None:
    tokens = [
        ("FEB", 0.96),
        ("07", 0.73),
        ("2020", 0.96),
    ]
    words = [
        PageWord.model_validate(
            word(
                token,
                x=0.08 + index * 0.12,
                y=0.09,
                block_id=1,
                line_id=1,
            ).model_dump()
            | {"source": "ocr", "confidence": confidence}
        )
        for index, (token, confidence) in enumerate(tokens)
    ]

    evidence = detect_visible_document_date([page(*words)], [discovery(1)])

    assert evidence.value == date(2020, 2, 7)
    assert evidence.precision == "day"


@pytest.mark.parametrize(
    ("tokens", "confidences"),
    [
        (["FEB", "07", "2020"], [0.73, 0.96, 0.96]),
        (["FEB", "07", "2020"], [0.96, 0.69, 0.96]),
    ],
)
def test_keeps_low_confidence_months_and_unreliable_days_fail_closed(
    tokens: list[str],
    confidences: list[float],
) -> None:
    words = [
        PageWord.model_validate(
            word(
                token,
                x=0.08 + index * 0.12,
                y=0.09,
                block_id=1,
                line_id=1,
            ).model_dump()
            | {"source": "ocr", "confidence": confidences[index]}
        )
        for index, token in enumerate(tokens)
    ]

    with pytest.raises(VisibleDateDetectionError) as error:
        detect_visible_document_date([page(*words)], [discovery(1)])

    assert error.value.code == "visible_date_not_found"


@pytest.mark.parametrize(
    "tokens",
    [
        ["October", "2016"],
        ["2016", "OCT"],
    ],
)
def test_uses_visible_month_as_a_conservative_date_boundary(
    tokens: list[str],
) -> None:
    words = [
        word(token, x=0.08 + index * 0.12, y=0.08, block_id=1, line_id=1)
        for index, token in enumerate(tokens)
    ]

    evidence = detect_visible_document_date([page(*words)], [discovery(1)])

    assert evidence.value == date(2016, 10, 1)
    assert evidence.precision == "month"
    assert evidence.line_text == " ".join(tokens)
    assert evidence.parser_version == "visible-date-v2"


def test_prefers_a_complete_visible_date_over_an_agreeing_visible_month() -> None:
    words = [
        word("October", x=0.08, y=0.08, block_id=1, line_id=1),
        word("2016", x=0.20, y=0.08, block_id=1, line_id=1),
        word("October", x=0.08, y=0.14, block_id=2, line_id=1),
        word("21,", x=0.20, y=0.14, block_id=2, line_id=1),
        word("2016", x=0.28, y=0.14, block_id=2, line_id=1),
    ]

    evidence = detect_visible_document_date([page(*words)], [discovery(1)])

    assert evidence.value == date(2016, 10, 21)
    assert evidence.precision == "day"
    assert evidence.line_text == "October 21, 2016"


def test_rejects_conflicting_visible_months() -> None:
    words = [
        word("October", x=0.08, y=0.08, block_id=1, line_id=1),
        word("2016", x=0.20, y=0.08, block_id=1, line_id=1),
        word("November", x=0.08, y=0.14, block_id=2, line_id=1),
        word("2016", x=0.20, y=0.14, block_id=2, line_id=1),
    ]

    with pytest.raises(VisibleDateDetectionError) as error:
        detect_visible_document_date([page(*words)], [discovery(1)])

    assert error.value.code == "visible_date_ambiguous"


def test_rejects_low_confidence_ocr_date_words() -> None:
    words = [
        PageWord.model_validate(
            word("1945-05-08", x=0.08, y=0.08, block_id=1, line_id=1).model_dump()
            | {"source": "ocr", "confidence": 0.49}
        )
    ]

    with pytest.raises(VisibleDateDetectionError) as error:
        detect_visible_document_date([page(*words)], [discovery(1)])

    assert error.value.code == "visible_date_not_found"


def test_accepts_repeated_occurrences_of_the_same_visible_date() -> None:
    words = [
        word("DATE:", x=0.08, y=0.08, block_id=1, line_id=1),
        word("1945-05-08", x=0.17, y=0.08, block_id=1, line_id=1),
        word("1945-05-08", x=0.08, y=0.16, block_id=2, line_id=1),
    ]

    evidence = detect_visible_document_date([page(*words)], [discovery(1)])

    assert evidence.value == date(1945, 5, 8)
    assert evidence.line_text == "DATE: 1945-05-08"


def test_rejects_multiple_distinct_visible_header_dates() -> None:
    words = [
        word("1945-05-08", x=0.08, y=0.08, block_id=1, line_id=1),
        word("1945-05-09", x=0.08, y=0.16, block_id=2, line_id=1),
    ]

    with pytest.raises(VisibleDateDetectionError) as error:
        detect_visible_document_date([page(*words)], [discovery(1)])

    assert error.value.code == "visible_date_ambiguous"


@pytest.mark.parametrize(
    "tokens",
    [
        [],
        ["DATE:", "05/08/1945"],
    ],
)
def test_rejects_missing_or_locale_ambiguous_dates(tokens: list[str]) -> None:
    words = [
        word(token, x=0.08 + index * 0.12, y=0.08, block_id=1, line_id=1)
        for index, token in enumerate(tokens)
    ]

    with pytest.raises(VisibleDateDetectionError) as error:
        detect_visible_document_date([page(*words)], [discovery(1)])

    assert error.value.code == "visible_date_not_found"


def test_accepts_an_isolated_date_below_the_first_page_header() -> None:
    words = [word("1945-05-08", x=0.08, y=0.24, block_id=3, line_id=1)]

    evidence = detect_visible_document_date([page(*words)], [discovery(1)])

    assert evidence.value == date(1945, 5, 8)
    assert evidence.parser_version == "visible-date-v3"


@pytest.mark.parametrize(("tokens", "precision", "month"), [
    (["1961"], "year", 1),
    (["Year:", "1961"], "year", 1),
    (["October", "1961"], "month", 10),
])
def test_accepts_partial_dates_in_the_first_page_footer(
    tokens: list[str], precision: str, month: int,
) -> None:
    words = [
        word(token, x=0.65 + index * 0.12, y=0.91, block_id=1, line_id=1)
        for index, token in enumerate(tokens)
    ]

    evidence = detect_visible_document_date([page(*words)], [discovery(1)])

    assert evidence.value == date(1961, month, 1)
    assert evidence.precision == precision
    assert evidence.parser_version == "visible-date-v3"


def test_prefers_a_header_date_over_a_date_on_another_page_or_in_the_footer() -> None:
    header = word("1945-05-08", x=0.08, y=0.08, block_id=1, line_id=1)
    footer = word("1952-07-02", x=0.08, y=0.9, block_id=2, line_id=1)
    later = word("1955-04-06", x=0.08, y=0.08, page_number=2)

    evidence = detect_visible_document_date(
        [page(header, footer), page(later, page_number=2)],
        [discovery(1), discovery(2)],
    )

    assert evidence.value == date(1945, 5, 8)
    assert evidence.parser_version == "visible-date-v1"


def test_uses_a_labeled_later_page_date_when_first_page_has_no_date() -> None:
    date_label = word("Dated:", x=0.1, y=0.6, page_number=2)
    date_text = word("1945-05-08", x=0.2, y=0.6, page_number=2)

    evidence = detect_visible_document_date(
        [page(), page(date_label, date_text, page_number=2)],
        [discovery(1), discovery(2)],
    )

    assert evidence.value == date(1945, 5, 8)
    assert evidence.page_number == 2


def test_rejects_conflicting_standalone_years_and_ignores_prose_years() -> None:
    words = [
        word("1945", x=0.1, y=0.4, block_id=1),
        word("1950", x=0.1, y=0.5, block_id=2),
        word("Reference", x=0.1, y=0.6, block_id=3),
        word("1940", x=0.3, y=0.6, block_id=3),
    ]
    with pytest.raises(VisibleDateDetectionError) as error:
        detect_visible_document_date([page(*words)], [discovery(1)])
    assert error.value.code == "visible_date_ambiguous"

    with pytest.raises(VisibleDateDetectionError) as error:
        detect_visible_document_date([page(*words[2:])], [discovery(1)])
    assert error.value.code == "visible_date_not_found"


def test_rejects_a_masked_year_on_a_later_page() -> None:
    year = word("1945", x=0.20, y=0.6, page_number=2)
    label = word("Year:", x=0.10, y=0.6, page_number=2)
    covered = mask("covered", x=0.19, y=0.59, width=0.10, height=0.05, page_number=2)

    with pytest.raises(VisibleDateDetectionError) as error:
        detect_visible_document_date(
            [page(), page(label, year, page_number=2)],
            [discovery(1), discovery(2, covered)],
        )
    assert error.value.code == "visible_date_not_found"


def test_rejects_a_date_embedded_in_narrative_header_band_text() -> None:
    tokens = ["The", "meeting", "was", "February", "19,", "1953"]
    words = [
        word(token, x=0.04 + index * 0.11, y=0.08, block_id=1, line_id=1)
        for index, token in enumerate(tokens)
    ]

    with pytest.raises(VisibleDateDetectionError) as error:
        detect_visible_document_date([page(*words)], [discovery(1)])

    assert error.value.code == "visible_date_not_found"


def test_rejects_a_date_covered_by_a_confirmed_mask() -> None:
    words = [
        word(
            "1945-05-08",
            x=0.1,
            y=0.08,
            width=0.14,
            height=0.03,
            block_id=1,
            line_id=1,
        )
    ]
    covered = mask(
        "auto-black-1-1",
        x=0.09,
        y=0.07,
        width=0.16,
        height=0.05,
    )

    with pytest.raises(VisibleDateDetectionError) as error:
        detect_visible_document_date(
            [page(*words)],
            [discovery(1, covered)],
        )

    assert error.value.code == "visible_date_not_found"
