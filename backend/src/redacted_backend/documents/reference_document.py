import re
from collections import Counter
from calendar import month_abbr, month_name
from functools import cached_property, lru_cache
from itertools import pairwise

import cv2
import numpy as np
import pymupdf
import pytesseract

from redacted_backend.documents.extract import _embedded_words, _has_page_scan
from redacted_backend.documents.masks import _visual_lines, discover_candidate_masks
from redacted_backend.documents.reference_match import (
    ReferenceMatch,
    _anchors,
    _character_key,
    _corroborates_target,
    _flanks,
    _overlap,
)
from redacted_backend.documents.reference_overlay import recover_overlays
from redacted_backend.documents.reference_registration import Bounds, ReferenceRegistration
from redacted_backend.domain.passages import PassageRect
from redacted_backend.domain.visible_examples import PageWord


_REDACTED = "[Still redacted]"
_MONTH_NAMES = {name.casefold() for name in [*month_abbr, *month_name] if name}


class ReferenceDocument:
    """Read the visible answer from an independently aligned later release."""

    def __init__(self, source: pymupdf.Document, reference: pymupdf.Document, *, overlay_client=None, budget=None):
        self.overlay_client = overlay_client
        self.budget = budget
        self._source = source
        self._reference = reference
        self._registration = ReferenceRegistration(reference)
        self._words = lru_cache(maxsize=24)(
            lambda number: _embedded_words(reference[number - 1], number)
        )

    def match_page(self, page: int, targets: list[list[PassageRect]]) -> list[ReferenceMatch]:
        source = self._source[page - 1]
        redactions = [rect for target in targets for rect in target]
        words = [
            word for word in _embedded_words(source, page)
            if not any(_inside(word, _rect_bounds(rect)) for rect in redactions)
        ]
        candidates = self._candidates(page, words)
        match = self._registration.identify(source, redactions, candidates)
        if match is None:
            match = self._fine_registration.identify(source, redactions, candidates)
        if match is None:
            return [ReferenceMatch(status="needs_review") for _ in targets]

        ref_page = self._reference[match.page - 1]
        ref_words = self._words(match.page)
        scanned = _has_page_scan(ref_page)
        reliable_words = not scanned and not _has_page_scan(source)
        masks = [
            mask.rect for mask in discover_candidate_masks(
                match.reference, ref_words, page_number=match.page
            ).masks if mask.confirmed
        ]
        results = []
        local_matches = {}
        for index, target in enumerate(targets):
            ordered = _contiguous(target, words)
            near = bool(ordered) and match.corroborates_edges(ordered[0], ordered[-1])
            local = None
            if not near and scanned and len(ordered) == 1:
                local = match.align_scan_line(ordered[0])
                near = local is not None or match.matches_block_neighbor(ordered[0])
            alignment = local or match
            if all(_mask_covers(match.reference, alignment.project(rect)) for rect in target):
                results.append(ReferenceMatch(status="still_redacted", page=match.page))
                continue
            bounds = [alignment.project(rect) for rect in ordered]
            if not ordered:
                results.append(ReferenceMatch(status="needs_review", page=match.page))
                continue
            if len(ordered) == 1:
                original = _rect_bounds(ordered[0])
                text_agrees = _corroborates_target(words, original, ref_words, bounds[0])
                before, after = _flanks(words, original)
                # Nearby template lines can match even when the field itself
                # changed. When both source flanks are reliable, check them.
                near = text_agrees if reliable_words and before and after else near or text_agrees
            if not near:
                results.append(ReferenceMatch(status="needs_review", page=match.page))
                continue
            result = _read_passage(ref_page, match.reference, ref_words, bounds, masks, scanned)
            results.append(result)
            if local is not None and result.status == "needs_review":
                local_matches[index] = local
        if self.overlay_client is not None:
            # A locally shifted line must use the same crop for visual review.
            groups = [[i for i in range(len(targets)) if i not in local_matches]]
            groups.extend([i] for i in local_matches)
            for indices in filter(None, groups):
                subset = [results[i] for i in indices]
                recover_overlays(self.overlay_client, self.budget, source, ref_page,
                                 local_matches.get(indices[0], match), [targets[i] for i in indices], subset)
                for index, result in zip(indices, subset, strict=True):
                    results[index] = result
        return results

    @cached_property
    def _fine_registration(self):
        return ReferenceRegistration(self._reference, fine=True)

    def _candidates(self, page: int, source_words: list[PageWord]) -> list[int]:
        pages = range(1, len(self._reference) + 1)
        if len(pages) <= 24:
            return list(pages)

        source_anchors = _anchors(source_words).keys()
        ranked = []
        for number, anchors in self._page_anchors.items():
            if common := len(anchors & source_anchors):
                ranked.append((2 * common / (len(anchors) + len(source_anchors)), number))
        ranked.sort(reverse=True)
        nearby = [number for number in range(page - 2, page + 3) if number in pages]
        return nearby + [number for _, number in ranked[:8]]

    @cached_property
    def _page_anchors(self) -> dict[int, set[str]]:
        return {
            number: set(_anchors(self._words(number)))
            for number in range(1, len(self._reference) + 1)
        }


def _contiguous(target: list[PassageRect], words: list[PageWord]) -> list[PassageRect]:
    if len(target) == 1:
        return target
    typical_height = min(rect.height for rect in target)
    ordered = sorted(target, key=lambda rect: (rect.y, rect.x))
    if max(rect.y for rect in target) - ordered[0].y < typical_height * 0.5:
        ordered.sort(key=lambda rect: rect.x)
    for first, second in pairwise(ordered):
        x_gap = second.x - first.x - first.width
        y_gap = second.y - first.y - first.height
        same_line = abs(second.y - first.y) <= typical_height * 0.5
        if same_line:
            if x_gap > typical_height * 0.9:
                return []
            gap = (
                first.x + first.width, min(first.y, second.y), second.x,
                max(first.y + first.height, second.y + second.height),
            )
        else:
            horizontal_overlap = (
                min(first.x + first.width, second.x + second.width) - max(first.x, second.x)
            )
            if y_gap > typical_height or horizontal_overlap <= 0:
                return []
            gap = (
                min(first.x, second.x), first.y + first.height,
                max(first.x + first.width, second.x + second.width), second.y,
            )
        if any(_inside(word, gap) for word in words):
            return []
    return ordered


def _read_passage(
    page: pymupdf.Page, image: np.ndarray, words: list[PageWord], targets: list[Bounds],
    masks: list[PassageRect], scanned: bool,
) -> ReferenceMatch:
    page_number = page.number + 1
    unresolved = ReferenceMatch(status="needs_review", page=page_number)
    parts = []
    has_hidden = False
    has_visible = False
    for bounds in targets:
        left, top, right, bottom = bounds
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            return unresolved
        matched = [word for word in words if _inside(word, bounds)]
        covering = [
            mask for mask in masks
            if _overlap(mask, *bounds) >= 0.10
            or any(_overlap(mask, *_rect_bounds(word)) >= 0.30 for word in matched)
        ]
        hidden_words = [
            word for word in matched if _mask_covers(image, _rect_bounds(word))
            or any(_overlap(mask, *_rect_bounds(word)) >= 0.30 for mask in covering)
        ]
        if covering or hidden_words or _mask_covers(image, bounds):
            has_hidden = True
            visible = [word for word in matched if word not in hidden_words]
            # A crop containing a still-covered scan needs a separate OCR pass
            # for each visible region. Do not expose its embedded OCR layer.
            if not scanned and visible and not _mask_covers(image, bounds):
                parts.append(_read_partial_text(visible, hidden_words, covering))
                has_visible = True
            else:
                parts.append(_REDACTED)
            continue
        layer = _read_words(matched)
        text = _read_scan(page, bounds, matched, layer, _date_slot(words, bounds)) if scanned else layer
        if not text:
            return unresolved
        parts.append(text)
        has_visible = True

    if not has_visible:
        return ReferenceMatch(status="still_redacted", page=page_number)
    text = " ".join(parts)
    if len(text) > 4_000:
        return unresolved
    return ReferenceMatch(
        status="partial" if has_hidden else "candidate", page=page_number, text=text,
    )


def _read_words(words: list[PageWord]) -> str:
    return "\n".join(
        " ".join(word.text for word in sorted(line, key=lambda word: word.x))
        for line in _visual_lines(words)
    )


def _read_partial_text(
    visible: list[PageWord], hidden: list[PageWord], masks: list[PassageRect],
) -> str:
    markers = [
        word.model_copy(update={"text": _REDACTED}) for word in hidden
    ] or [
        visible[0].model_copy(update={**mask.model_dump(), "text": _REDACTED})
        for mask in masks
    ]
    return re.sub(
        rf"(?:{re.escape(_REDACTED)}\s+)+{re.escape(_REDACTED)}", _REDACTED,
        _read_words([*visible, *markers]),
    )


def _read_scan(
    page: pymupdf.Page, bounds: Bounds, words: list[PageWord], layer: str, date_slot: bool,
) -> str | None:
    left, top, right, bottom = bounds
    region = pymupdf.Rect(
        left * page.rect.width, top * page.rect.height,
        right * page.rect.width, bottom * page.rect.height,
    )
    dpi = min(360, max(144, int(1400 * 72 / max(region.width, region.height))))
    pix = page.get_pixmap(clip=region, dpi=dpi, colorspace=pymupdf.csGRAY)
    crop = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    ink = crop < 120
    if ink.sum() < 8 or ink.mean() > 0.70:
        return None
    threshold = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    multiline = len(_visual_lines(words)) > 1 or (not words and region.height > 32)
    modes = (6, 11) if multiline else (7, 13)
    readings = [_ocr(image, f"--psm {mode}") for image, mode in zip((crop, threshold), modes, strict=True)]
    first, second = readings
    key = _character_key(first)
    if key and key == _character_key(layer) and first.split() == second.split():
        return first
    if any(_crop_supports_layer(layer, reading) for reading in readings):
        return layer
    if date_slot:
        return _read_day(crop)
    if key and not _character_key(layer):
        if key == _character_key(second):
            return first
        third = _ocr(threshold, "--psm 6")
        if key == _character_key(third):
            return first
        if multiline and len(first.splitlines()) >= 4:
            # Independent segmentation can split a paragraph differently. Require
            # agreement for every line rather than an overall similarity score.
            scaled = cv2.resize(crop, None, fx=1.20, fy=1.20, interpolation=cv2.INTER_CUBIC)
            return _consensus_lines(first, third, _ocr(scaled, "--psm 6"))
    return None


def _consensus_lines(*readings: str) -> str | None:
    lines = [[line for line in reading.splitlines() if _character_key(line)] for reading in readings]
    if len({len(group) for group in lines}) != 1 or not lines[0]:
        return None
    result = []
    for alternatives in zip(*lines, strict=True):
        keys = [_character_key(line) for line in alternatives]
        agreed, votes = Counter(keys).most_common(1)[0]
        if votes < 2:
            return None
        result.append(alternatives[keys.index(agreed)])
    return "\n".join(result)


def _crop_supports_layer(layer: str, reading: str) -> bool:
    key = _character_key(layer)
    printed = _character_key(reading)
    if not key:
        return False
    if key == printed:
        return True
    # A crop can catch a few extra edge pixels from a neighboring visible word.
    return len(key) >= 12 and key in printed and len(printed) - len(key) <= 3


def _date_slot(words: list[PageWord], bounds: Bounds) -> bool:
    before, after = _flanks(words, bounds)
    return bool(before and before[-1] in _MONTH_NAMES and after and re.fullmatch(r"\d{4}", after[0]))


def _read_day(crop: np.ndarray) -> str | None:
    digits = "-c tessedit_char_whitelist=0123456789"
    columns = np.flatnonzero(np.count_nonzero(crop < 120, axis=0) >= 2)
    if not len(columns):
        return None
    groups = np.split(columns, np.flatnonzero(np.diff(columns) > 2) + 1)
    if not 1 <= len(groups) <= 2:
        return None
    whole = _ocr(_trim(crop), f"--psm 10 {digits}")
    single_digits = []
    for group in groups:
        glyph = _trim(crop[:, group[0]:group[-1] + 1])
        smaller = cv2.resize(glyph, None, fx=0.65, fy=0.65, interpolation=cv2.INTER_AREA)
        stroke = np.ones((2, 2), dtype=np.uint8)
        votes = Counter(
            _ocr(image, f"--psm {mode} {digits}")
            for image, mode in [
                (glyph, 10), (glyph, 13), (smaller, 13),
                (cv2.erode(glyph, stroke), 13), (cv2.morphologyEx(glyph, cv2.MORPH_OPEN, stroke), 10),
            ]
        )
        agreed = [digit for digit, count in votes.items() if len(digit) == 1 and count >= 2]
        if not agreed:
            return None
        single_digits.extend(agreed)
    answer = "".join(single_digits)
    if len(whole) == len(answer) and whole != answer:
        return None
    return answer if re.fullmatch(r"0?[1-9]|[12][0-9]|3[01]", answer) else None


def _trim(image: np.ndarray) -> np.ndarray:
    ink = cv2.findNonZero((image < 160).astype(np.uint8))
    left, top, width, height = cv2.boundingRect(ink)
    return image[top:top + height, left:left + width]


def _ocr(image: np.ndarray, config: str) -> str:
    padded = cv2.copyMakeBorder(image, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
    try:
        return pytesseract.image_to_string(padded, config=config, timeout=5).strip()
    except (RuntimeError, pytesseract.TesseractNotFoundError):
        return ""


def _mask_covers(image: np.ndarray, bounds: Bounds) -> bool:
    left, top, right, bottom = bounds
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        return False
    # Measure the interior so a few pixels of registration drift at the edges
    # do not make a fully covered span look partly readable.
    height, width = image.shape
    dx, dy = (right - left) * 0.15, (bottom - top) * 0.15
    crop = image[
        round((top + dy) * height):round((bottom - dy) * height),
        round((left + dx) * width):round((right - dx) * width),
    ]
    return crop.size >= 10 and float(np.mean(crop < 55)) >= 0.83


def _inside(word: PageWord, bounds: Bounds) -> bool:
    left, top, right, bottom = bounds
    center_x, center_y = word.x + word.width / 2, word.y + word.height / 2
    width = min(right, word.x + word.width) - max(left, word.x)
    return left <= center_x <= right and top <= center_y <= bottom and width >= word.width * 0.75


def _rect_bounds(rect: PassageRect | PageWord) -> Bounds:
    return rect.x, rect.y, rect.x + rect.width, rect.y + rect.height
