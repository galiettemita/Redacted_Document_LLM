from __future__ import annotations

import re
import statistics
from itertools import pairwise

import cv2
import numpy as np
import pytesseract
from PIL import Image

from redacted_backend.domain.passages import PassageRect
from redacted_backend.domain.visible_examples import (
    MaskCandidate,
    MaskDiscovery,
    PageWord,
)


def discover_candidate_masks(
    page_image: np.ndarray | Image.Image,
    words: list[PageWord],
    *,
    page_number: int,
) -> MaskDiscovery:
    image = np.asarray(page_image)
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.astype(np.uint8)
    height, width = gray.shape[:2]
    _, black_binary = cv2.threshold(gray, 55, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(
        black_binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    black_rectangles: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, candidate_width, candidate_height = cv2.boundingRect(contour)
        if candidate_width < width * 0.02 or candidate_height < height * 0.008:
            continue
        # A circular seal can contain many long, dark runs. Check the shape
        # of its outline before splitting it into bands.
        if 0.75 < candidate_width / candidate_height < 1.33:
            polygon = cv2.convexHull(contour)
            perimeter = cv2.arcLength(polygon, True)
            if perimeter and 4 * np.pi * cv2.contourArea(polygon) / perimeter**2 > 0.88:
                continue
        crop = black_binary[y : y + candidate_height, x : x + candidate_width]
        if _has_reversed_lettering(crop):
            continue
        black_rectangles.extend(
            _decompose_connected_black_shape(
                black_binary,
                x=x,
                y=y,
                width=candidate_width,
                height=candidate_height,
            )
        )

    candidates: list[MaskCandidate] = []
    for x, y, candidate_width, candidate_height in sorted(
        black_rectangles,
        key=lambda rect: (rect[1], rect[0]),
    ):
        normalized_width = candidate_width / width
        normalized_height = candidate_height / height
        if (
            normalized_width < 0.02
            or normalized_height < 0.008
            or normalized_width > 0.95
            or normalized_height > 0.5
        ):
            continue
        candidates.append(
            MaskCandidate(
                id=f"auto-black-{page_number}-{len(candidates) + 1}",
                page_number=page_number,
                rect=PassageRect(
                    x=x / width,
                    y=y / height,
                    width=normalized_width,
                    height=normalized_height,
                ),
                kind="black",
                confidence=1.0,
                confirmed=True,
            )
        )

    candidates.extend(_outlined_white_masks(gray, words, page_number))
    candidates.extend(
        _covered_embedded_word_candidates(
            gray=gray,
            words=words,
            page_number=page_number,
            starting_index=len(candidates),
        )
    )
    candidates.extend(_white_gap_candidates(words, page_number, len(candidates)))
    coverage_confident = len(words) >= 3 or (len(words) >= 2 and bool(candidates))
    warnings = [] if coverage_confident else ["insufficient_visible_content"]
    return MaskDiscovery(
        page_number=page_number,
        masks=candidates,
        coverage_confident=coverage_confident,
        warnings=warnings,
    )


def _has_reversed_lettering(crop: np.ndarray) -> bool:
    height, width = crop.shape
    if height < 10 or width < 2 * height or np.mean(crop) < 128:
        return False
    # Interior islands of similar height on one baseline are reversed text.
    stats = cv2.connectedComponentsWithStats(255 - crop)[2][1:]
    centers = [
        y + h / 2
        for x, y, w, h, area in stats
        if x > 0
        and y > 0
        and x + w < width
        and y + h < height
        and 0.22 * height <= h <= 0.95 * height
        and w >= 2
        and area >= 0.02 * h * h
    ]
    return any(
        sum(abs(other - center) < height * 0.12 for other in centers) >= 3
        for center in centers
    )


def _outlined_white_masks(
    gray: np.ndarray,
    words: list[PageWord],
    page_number: int,
) -> list[MaskCandidate]:
    height, width = gray.shape
    # Empty cells in forms can also have four sides. Require a release
    # marking beside the outline before making it a prediction target.
    code = re.compile(r"(?:NR|\(?b\)?\(?[1-9]\)?|[)X(]\(?[1-9]\))", re.I)
    labels = [
        (word.x, word.y + word.height / 2)
        for word in words
        if code.fullmatch(word.text) and (word.x > 0.83 or word.x < 0.16)
    ]
    checked_margin = False
    ink = np.uint8(gray < 242) * 255
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, components, stats, _ = cv2.connectedComponentsWithStats(
        255 - closed, connectivity=4
    )
    masks = []
    for index, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if (
            x == 0
            or y == 0
            or x + w == width
            or y + h == height
            or w < width * 0.018
            or h < height * 0.006
            or area < w * h * 0.30
        ):
            continue
        bands = _outline_bands(components[y : y + h, x : x + w] == index, area, height)
        if not bands:
            continue

        def beside(label):
            lx, ly = label
            return y - h * 0.10 <= ly * height <= y + h * 1.10 and (
                lx * width >= x + w - 2 or lx * width < x
            )

        if not any(map(beside, labels)) and not checked_margin:
            checked_margin = True
            # Some scans have a noisy embedded text layer in the margin.
            # Read the narrow printed label column only once per page.
            margin_x = int(0.88 * width)
            data = _read_margin(gray, margin_x)
            for i, token in enumerate(data["text"]):
                if code.fullmatch(token.strip()):
                    labels.append(_margin_position(data, i, margin_x, width, height))

            # A shaded frame sometimes joins the N at the start of NR.
            # Confirm the letters in a tighter crop before accepting that reading.
            if any(re.fullmatch(r".{1,2}NR", token.strip(), re.I) for token in data["text"]):
                outer_x = (margin_x + width) // 2
                outer = _read_margin(gray, outer_x)
                for i, token in enumerate(outer["text"]):
                    if token.strip().upper() == "NR":
                        labels.append(_margin_position(outer, i, outer_x, width, height))
        if not any(map(beside, labels)):
            continue
        for part, (lo, top, hi, bottom) in enumerate(bands):
            masks.append(
                MaskCandidate(
                    id=f"outline-{page_number}-{index}-{part}",
                    page_number=page_number,
                    rect=PassageRect(
                        x=(x + lo) / width,
                        y=(y + top) / height,
                        width=(hi - lo) / width,
                        height=(bottom - top) / height,
                    ),
                    kind="white",
                    confidence=0.95,
                    confirmed=True,
                )
            )
    return masks


def _read_margin(gray: np.ndarray, x: int) -> dict:
    try:
        return pytesseract.image_to_data(
            gray[:, x:], config="--psm 11", output_type=pytesseract.Output.DICT
        )
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError):
        return {"text": []}


def _margin_position(data, index, x, width, height):
    return (
        (x + data["left"][index]) / width,
        (data["top"][index] + data["height"][index] / 2) / height,
    )


def _outline_bands(
    region: np.ndarray, area: int, height: int
) -> list[tuple[int, int, int, int]]:
    h, w = region.shape
    left = np.argmax(region, axis=1)
    right = w - np.argmax(region[:, ::-1], axis=1)
    # Preserve line wraps: a stepped outline covers a different span on
    # each line. A single enclosing rectangle would cover visible text.
    jumps = (
        np.flatnonzero(
            np.maximum(abs(np.diff(left)), abs(np.diff(right))) > max(4, w * 0.035)
        )
        + 1
    )
    bands = []
    for top, bottom in pairwise([0, *jumps.tolist(), h]):
        if bottom - top < max(3, height * 0.002):
            continue
        lo = int(np.median(left[top:bottom]))
        hi = int(np.median(right[top:bottom]))
        section = region[top:bottom, lo:hi]
        if hi <= lo or section.mean() < 0.95:
            return []
        bands.append((lo, top, hi, bottom))
    fitted_area = sum((hi - lo) * (bottom - top) for lo, top, hi, bottom in bands)
    if len(bands) > 6 or abs(fitted_area - area) > area * 0.10:
        return []
    return bands


def _decompose_connected_black_shape(
    binary: np.ndarray,
    *,
    x: int,
    y: int,
    width: int,
    height: int,
) -> list[tuple[int, int, int, int]]:
    page_width = binary.shape[1]
    minimum_run = max(1, int(np.ceil(page_width * 0.02)))
    maximum_hole = max(1, round(page_width * 0.01))
    crop = binary[y : y + height, x : x + width] > 0
    rows = [
        _long_black_runs(row, minimum_run=minimum_run, maximum_hole=maximum_hole)
        for row in crop
    ]

    rectangles: list[tuple[int, int, int, int]] = []
    band_start: int | None = None
    band_rows: list[list[tuple[int, int]]] = []
    previous: list[tuple[int, int]] | None = None

    def finish_band(end: int) -> None:
        nonlocal band_start, band_rows, previous
        if band_start is None or not band_rows:
            band_start = None
            band_rows = []
            previous = None
            return
        for index in range(len(band_rows[0])):
            left = min(row[index][0] for row in band_rows)
            right = max(row[index][1] for row in band_rows)
            rectangles.append(
                (x + left, y + band_start, right - left, end - band_start)
            )
        band_start = None
        band_rows = []
        previous = None

    for row_index, intervals in enumerate(rows):
        if not intervals:
            finish_band(row_index)
            continue
        if previous is not None and not _same_black_band(previous, intervals):
            finish_band(row_index)
        if band_start is None:
            band_start = row_index
        band_rows.append(intervals)
        previous = intervals
    finish_band(height)
    return rectangles


def _long_black_runs(
    row: np.ndarray,
    *,
    minimum_run: int,
    maximum_hole: int,
) -> list[tuple[int, int]]:
    padded = np.concatenate((np.array([False]), row, np.array([False])))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    runs = [
        (int(start), int(end))
        for start, end in zip(changes[::2], changes[1::2], strict=True)
        if end - start >= minimum_run
    ]
    merged: list[tuple[int, int]] = []
    for start, end in runs:
        if merged and start - merged[-1][1] <= maximum_hole:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _same_black_band(
    first: list[tuple[int, int]],
    second: list[tuple[int, int]],
) -> bool:
    if len(first) != len(second):
        return False
    for (first_start, first_end), (second_start, second_end) in zip(
        first,
        second,
        strict=True,
    ):
        intersection = max(
            0,
            min(first_end, second_end) - max(first_start, second_start),
        )
        union = max(first_end, second_end) - min(first_start, second_start)
        if union <= 0 or intersection / union < 0.6:
            return False
    return True


def _covered_embedded_word_candidates(
    *,
    gray: np.ndarray,
    words: list[PageWord],
    page_number: int,
    starting_index: int,
) -> list[MaskCandidate]:
    height, width = gray.shape[:2]
    ratios: list[tuple[PageWord, float]] = []
    for word in words:
        if word.source.value != "embedded":
            continue
        left = max(0, min(width - 1, round(word.x * width)))
        top = max(0, min(height - 1, round(word.y * height)))
        right = max(left + 1, min(width, round((word.x + word.width) * width)))
        bottom = max(top + 1, min(height, round((word.y + word.height) * height)))
        crop = gray[top:bottom, left:right]
        ratios.append((word, float(np.mean(crop < 180))))
    if sum(ratio >= 0.02 for _, ratio in ratios) < 2:
        return []
    candidates: list[MaskCandidate] = []
    for word, ratio in ratios:
        if ratio >= 0.005:
            continue
        candidates.append(
            MaskCandidate(
                id=(
                    f"auto-white-covered-{page_number}-"
                    f"{starting_index + len(candidates) + 1}"
                ),
                page_number=page_number,
                rect=word.rect,
                kind="white",
                confidence=0.95,
                confirmed=True,
            )
        )
    return candidates


def _white_gap_candidates(
    words: list[PageWord],
    page_number: int,
    starting_index: int,
) -> list[MaskCandidate]:
    character_widths = [
        word.width / len(word.text)
        for word in words
        if word.text and len(word.text) > 0
    ]
    if len(character_widths) < 2:
        return []
    gap_threshold = max(0.08, statistics.median(character_widths) * 12)
    by_line: dict[tuple[int, int], list[PageWord]] = {}
    for word in words:
        by_line.setdefault((word.block_id, word.line_id), []).append(word)

    candidates: list[MaskCandidate] = []
    seen: set[tuple[float, float, float, float]] = set()
    for line_words in by_line.values():
        _append_white_gaps(
            candidates,
            seen,
            line_words,
            page_number=page_number,
            starting_index=starting_index,
            gap_threshold=gap_threshold,
            cross_block=False,
        )
    for line_words in _visual_lines(words):
        _append_white_gaps(
            candidates,
            seen,
            line_words,
            page_number=page_number,
            starting_index=starting_index,
            gap_threshold=gap_threshold,
            cross_block=True,
        )
    return candidates


def _append_white_gaps(
    candidates: list[MaskCandidate],
    seen: set[tuple[float, float, float, float]],
    line_words: list[PageWord],
    *,
    page_number: int,
    starting_index: int,
    gap_threshold: float,
    cross_block: bool,
) -> None:
    ordered = sorted(line_words, key=lambda word: word.x)
    for left, right in pairwise(ordered):
        if cross_block and (left.block_id, left.line_id) == (
            right.block_id,
            right.line_id,
        ):
            continue
        gap_start = left.x + left.width
        gap_width = right.x - gap_start
        if gap_width < gap_threshold or (cross_block and gap_width > 0.20):
            continue
        y = min(left.y, right.y)
        bottom = max(left.y + left.height, right.y + right.height)
        key = tuple(round(value, 6) for value in (gap_start, y, gap_width, bottom - y))
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            MaskCandidate(
                id=(f"auto-white-{page_number}-{starting_index + len(candidates) + 1}"),
                page_number=page_number,
                rect=PassageRect(
                    x=gap_start,
                    y=y,
                    width=gap_width,
                    height=bottom - y,
                ),
                kind="white",
                confidence=0.35,
                confirmed=False,
            )
        )


def _visual_lines(words: list[PageWord]) -> list[list[PageWord]]:
    lines: list[list[PageWord]] = []
    for word in sorted(words, key=lambda item: (item.y, item.x)):
        center = word.y + word.height / 2
        matching = next(
            (
                line
                for line in lines
                if abs(
                    center
                    - statistics.median(item.y + item.height / 2 for item in line)
                )
                <= 0.6
                * max(word.height, statistics.median(item.height for item in line))
            ),
            None,
        )
        if matching is None:
            lines.append([word])
        else:
            matching.append(word)
    return lines
