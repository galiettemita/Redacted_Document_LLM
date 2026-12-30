from __future__ import annotations

import re
from datetime import date

from redacted_backend.domain.documents import VisibleDateEvidence
from redacted_backend.domain.passages import PassageRect
from redacted_backend.domain.visible_examples import (
    MaskDiscovery,
    PageWord,
    PageWords,
    VisibleDatePrecision,
    WordSource,
)

_HEADER_BOTTOM = 0.20
_MIN_OCR_CONFIDENCE = 0.75
_MIN_NUMERIC_DAY_OCR_CONFIDENCE = 0.70
_MONTHS = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}
_MONTH_PATTERN = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATE_PREFIX = r"(?:(?:date|dated)\s*:\s*)?"
_DATE_LABEL = re.compile(r"^(?:date|dated|year)\s*:", re.IGNORECASE)
_ISO_DATE = re.compile(
    rf"{_DATE_PREFIX}(?P<year>\d{{4}})-(?P<month>\d{{2}})-(?P<day>\d{{2}})\.?",
    re.IGNORECASE,
)
_MONTH_FIRST = re.compile(
    rf"{_DATE_PREFIX}(?P<month>{_MONTH_PATTERN})\.?\s+"
    rf"(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s+"
    rf"(?P<year>\d{{4}})\.?",
    re.IGNORECASE,
)
_DAY_FIRST = re.compile(
    rf"{_DATE_PREFIX}(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+"
    rf"(?P<month>{_MONTH_PATTERN})\.?\s*,?\s+"
    rf"(?P<year>\d{{4}})\.?",
    re.IGNORECASE,
)
_MONTH_ONLY = re.compile(
    rf"{_DATE_PREFIX}(?P<month>{_MONTH_PATTERN})\.?\s+(?P<year>\d{{4}})\.?",
    re.IGNORECASE,
)
_YEAR_MONTH_ONLY = re.compile(
    rf"{_DATE_PREFIX}(?P<year>\d{{4}})\s+(?P<month>{_MONTH_PATTERN})\.?",
    re.IGNORECASE,
)
_YEAR_ONLY = re.compile(
    r"(?:(?:date|dated|year)\s*:\s*)?(?P<year>[1-9][0-9]{3})\.?",
    re.IGNORECASE,
)
_PRECISION = {"year": 0, "month": 1, "day": 2}
ParsedDate = tuple[date, VisibleDatePrecision]


class VisibleDateDetectionError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def detect_visible_document_date(
    pages: list[PageWords],
    discoveries: list[MaskDiscovery],
) -> VisibleDateEvidence:
    """Prefer a visible first-page date, with a later-page fallback."""

    first_page = next((page for page in pages if page.page_number == 1), None)
    if first_page is None:
        raise VisibleDateDetectionError(
            "visible_date_not_found",
            "No first page was available for visible date detection",
        )
    masks = {
        item.page_number: [mask.rect for mask in item.masks if mask.confirmed]
        for item in discoveries
    }
    header_matches = _visible_matches(
        first_page,
        masks.get(1, []),
        header_only=True,
    )
    if header_matches:
        return _choose_date(header_matches)

    first_page_matches = _visible_matches(first_page, masks.get(1, []))
    first_page_dates = [
        match for match in first_page_matches if match.precision != "year"
    ]
    if first_page_dates:
        return _choose_date(first_page_dates)
    if first_page_matches:
        return _choose_date(first_page_matches)

    later_matches = [
        match
        for page in pages
        if page.page_number > 1
        for match in _visible_matches(page, masks.get(page.page_number, []))
    ]
    if later_matches:
        return _choose_date(later_matches)
    raise VisibleDateDetectionError(
        "visible_date_not_found",
        "No supported document date or year was found in visible text",
    )


def _visible_matches(
    page: PageWords, masks: list[PassageRect], *, header_only: bool = False
) -> list[VisibleDateEvidence]:
    lines: dict[tuple[int, int], list[PageWord]] = {}
    for word in page.words:
        if header_only and word.y >= _HEADER_BOTTOM:
            continue
        if any(_intersects(word.rect, mask) for mask in masks):
            continue
        lines.setdefault((word.block_id, word.line_id), []).append(word)

    matches: list[VisibleDateEvidence] = []
    for words in lines.values():
        ordered = sorted(words, key=lambda item: (item.x, item.y))
        line_text = " ".join(word.text for word in ordered).strip()
        labeled = _DATE_LABEL.match(line_text) is not None
        if page.page_number > 1 and not labeled and any(
            word.y >= _HEADER_BOTTOM for word in ordered
        ):
            continue
        parsed_dates = _parse_dates(
            line_text,
            allow_year=not header_only and (page.page_number == 1 or labeled),
        )
        if header_only and not parsed_dates:
            parsed_dates = _parse_split_header_day(ordered)
        if not _ocr_line_is_reliable(ordered, parsed_dates):
            continue
        for parsed_date, precision in parsed_dates:
            matches.append(
                VisibleDateEvidence(
                    value=parsed_date,
                    page_number=page.page_number,
                    line_text=line_text,
                    words=ordered,
                    precision=precision,
                    parser_version=(
                        ("visible-date-v2" if precision == "month" else "visible-date-v1")
                        if header_only
                        else "visible-date-v3"
                    ),
                )
            )

    return matches


def _parse_split_header_day(words: list[PageWord]) -> list[ParsedDate]:
    if len(words) != 4:
        return []
    month, tens, ones, year = words
    if any(len(word.text) != 1 or not word.text.isdecimal() for word in (tens, ones)):
        return []
    # The text layer can split adjacent printed digits into two words.
    gap = ones.x - (tens.x + tens.width)
    digit_width = min(tens.width, ones.width)
    if not -digit_width < gap <= digit_width / 2:
        return []
    return _parse_dates(
        f"{month.text} {tens.text}{ones.text} {year.text}",
        allow_year=False,
    )


def _choose_date(matches: list[VisibleDateEvidence]) -> VisibleDateEvidence:
    best = max(matches, key=lambda match: _PRECISION[match.precision])
    if any(not _date_agrees(best, match) for match in matches):
        raise VisibleDateDetectionError(
            "visible_date_ambiguous",
            "Multiple conflicting document dates or years were found in visible text",
        )
    return best


def _date_agrees(best: VisibleDateEvidence, other: VisibleDateEvidence) -> bool:
    if other.precision == "year":
        return best.value.year == other.value.year
    if other.precision == "month":
        return (best.value.year, best.value.month) == (
            other.value.year,
            other.value.month,
        )
    return best.value == other.value


def _parse_dates(text: str, *, allow_year: bool) -> list[ParsedDate]:
    parsed: list[ParsedDate] = []
    iso_match = _ISO_DATE.fullmatch(text)
    if iso_match is not None:
        _append_valid_day(
            parsed,
            int(iso_match.group("year")),
            int(iso_match.group("month")),
            int(iso_match.group("day")),
        )
    for pattern in (_MONTH_FIRST, _DAY_FIRST):
        match = pattern.fullmatch(text)
        if match is not None:
            month_name = match.group("month").lower()
            _append_valid_day(
                parsed,
                int(match.group("year")),
                _MONTHS[month_name],
                int(match.group("day")),
            )
    for pattern in (_MONTH_ONLY, _YEAR_MONTH_ONLY):
        match = pattern.fullmatch(text)
        if match is not None and int(match.group("year")) > 0:
            candidate = date(
                int(match.group("year")),
                _MONTHS[match.group("month").lower()],
                1,
            )
            item: ParsedDate = (candidate, "month")
            if item not in parsed:
                parsed.append(item)
    if allow_year and (match := _YEAR_ONLY.fullmatch(text)) is not None:
        parsed.append((date(int(match.group("year")), 1, 1), "year"))
    return parsed


def _ocr_line_is_reliable(
    words: list[PageWord],
    parsed_dates: list[ParsedDate],
) -> bool:
    low_confidence = [
        word
        for word in words
        if word.source == WordSource.OCR and word.confidence < _MIN_OCR_CONFIDENCE
    ]
    if not low_confidence:
        return True
    if len(low_confidence) != 1 or len(parsed_dates) != 1:
        return False
    word = low_confidence[0]
    parsed_date, precision = parsed_dates[0]
    if precision != "day" or word.confidence < _MIN_NUMERIC_DAY_OCR_CONFIDENCE:
        return False
    numeric_day = re.fullmatch(
        r"(?P<day>\d{1,2})(?:st|nd|rd|th)?[,.]?",
        word.text.strip(),
        re.IGNORECASE,
    )
    return numeric_day is not None and int(numeric_day.group("day")) == parsed_date.day


def _append_valid_day(
    parsed: list[ParsedDate],
    year: int,
    month: int,
    day: int,
) -> None:
    try:
        candidate = date(year, month, day)
    except ValueError:
        return
    item: ParsedDate = (candidate, "day")
    if item not in parsed:
        parsed.append(item)


def _intersects(first: PassageRect, second: PassageRect) -> bool:
    return not (
        first.x + first.width <= second.x
        or second.x + second.width <= first.x
        or first.y + first.height <= second.y
        or second.y + second.height <= first.y
    )
