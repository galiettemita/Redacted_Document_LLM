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
    # A contour can enclose the entire photo. Remove only the scanner rails
    # before contour discovery so masks inside or touching the frame survive.
    cleared = False
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        crop = black_binary[y : y + h, x : x + w]
        if (
            h < 0.025 * height
            and w > 0.65 * width
            and (y < 0.04 * height or y + h > 0.96 * height)
        ):
            crop[:] = 0
            cleared = True
        elif _is_scan_frame(crop, width, height):
            # Clear long runs only near the perimeter, preserving attached
            # printing extending into the interior of the scan.
            for strip in (crop[:, : max(1, w // 15)], crop[:, -max(1, w // 15) :]):
                strip[:, np.mean(strip != 0, axis=0) > 0.60] = 0
            for strip in (crop[: max(1, h // 15)], crop[-max(1, h // 15) :]):
                strip[np.mean(strip != 0, axis=1) > 0.60, :] = 0
            cleared = True
    if cleared:
        contours, _ = cv2.findContours(
            black_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
    display_letters = _display_letters(contours, words, width, height)
    black_rectangles: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, candidate_width, candidate_height = cv2.boundingRect(contour)
        if (x, y, candidate_width, candidate_height) in display_letters:
            continue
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
        if _is_framed_seal(crop) or _has_arrowhead(contour):
            continue
        if _has_reversed_lettering(crop):
            continue
        # On a textured blackout, isolated light specks split every long
        # horizontal run. Close only pinholes inside this dark component.
        repair_ink = candidate_width > 0.065 * width and crop.mean() > 100
        if repair_ink:
            diameter = max(3, round(width * 0.003) | 1)
            crop = cv2.morphologyEx(
                crop, cv2.MORPH_CLOSE, np.ones((diameter, diameter), np.uint8)
            )
        if repair_ink and _dense_ink_patch(crop):
            # Ignore a thin pen tail attached to an otherwise dense patch.
            ys = np.flatnonzero(np.mean(crop != 0, axis=1) >= 0.40)
            xs = np.flatnonzero(np.mean(crop != 0, axis=0) >= 0.40)
            black_rectangles.append(
                (
                    x + int(xs[0]),
                    y + int(ys[0]),
                    int(xs[-1] - xs[0] + 1),
                    int(ys[-1] - ys[0] + 1),
                )
            )
            continue
        black_rectangles.extend(
            _decompose_connected_black_shape(
                black_binary,
                crop=crop,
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
        # A sloping scan edge has a tall bounding box but very little
        # vertical ink at each horizontal position.
        if normalized_width > 0.18 and (
            y < 0.045 * height or y + candidate_height > 0.95 * height
        ):
            patch = black_binary[y : y + candidate_height, x : x + candidate_width]
            # A centered release stamp can interrupt the photographed edge.
            # Look for the rail continuing on the other side of the stamp.
            if normalized_width < 0.65 and normalized_height < 0.012:
                strip = black_binary[
                    max(0, y - candidate_height) : y + 2 * candidate_height
                ]
                occupied = np.count_nonzero(strip, axis=0) >= max(
                    2, candidate_height // 4
                )
                if (
                    np.mean(occupied) > 0.65
                    and np.mean(occupied) - normalized_width > 0.25
                ):
                    continue
            if np.median(np.count_nonzero(patch, axis=0)) < 0.0065 * height:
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


def _display_letters(contours, words, width, height):
    # Individually connected, heavy title letters can be as large as a mask.
    # Require a painted row of similar glyphs and overlapping alphabetic OCR.
    titles = [v for v in words if v.height > 0.024 and v.text.isalpha()]
    if not titles:
        return set()
    glyphs = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if 0.02 * height < h < 0.13 * height and 0.09 * h < w < 1.5 * h:
            glyphs.append(((x, y, w, h), cv2.contourArea(contour) < 0.85 * w * h))
    letters = set()
    for word in titles:
        x1, y1, x2, y2 = (
            word.x * width,
            word.y * height,
            (word.x + word.width) * width,
            (word.y + word.height) * height,
        )
        line = [
            (r, curved)
            for r, curved in glyphs
            if abs(r[1] - y1) < (y2 - y1) * 0.22
            and abs(r[1] + r[3] - y2) < (y2 - y1) * 0.22
            and x1 - 2 * (y2 - y1) < r[0] + r[2] / 2 < x2 + 2 * (y2 - y1)
        ]
        if len(line) >= 3 and sum(curved for _, curved in line) >= 2:
            letters.update(r for r, _ in line)
    return letters


def _is_scan_frame(crop, page_width, page_height):
    h, w = crop.shape
    if h < 0.65 * page_height:
        return False
    if w < 0.65 * page_width:
        return False
    # A joined pair of dark scanner rails otherwise breaks into dozens of bars.
    rim = max(2, round(0.05 * w))
    column_fill = np.mean(crop != 0, axis=0)
    return (
        min(column_fill[:rim].max(), column_fill[-rim:].max()) > 0.65
        and np.mean(crop[h // 8 : -h // 8, rim:-rim] != 0) < 0.12
    )


def _is_framed_seal(crop):
    h, w = crop.shape
    if not 0.75 < w / h < 1.33:
        return False
    holes, _ = cv2.findContours(255 - crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for hole in holes:
        area = cv2.contourArea(hole)
        if not 0.25 * h * w < area < 0.9 * h * w:
            continue
        perimeter = cv2.arcLength(hole, True)
        if perimeter and 4 * np.pi * area / perimeter**2 > 0.8:
            return True
    return False


def _has_arrowhead(contour):
    """Look for the pointed tip and two inset shoulders of a printed arrow."""
    perimeter = cv2.arcLength(contour, True)
    corners = cv2.approxPolyDP(contour, 0.012 * perimeter, True)[:, 0, :]
    if not 7 <= len(corners) <= 10:
        return False
    for i, tip in enumerate(corners):
        a, b = corners[i - 1] - tip, corners[(i + 1) % len(corners)] - tip
        axis = int(np.argmax(np.abs(a + b)))
        across = 1 - axis
        if a[axis] * b[axis] <= 0 or a[across] * b[across] >= 0:
            continue
        if min(abs(a[axis]), abs(b[axis])) < 0.09 * perimeter:
            continue
        if max(abs(a[axis] - b[axis]), abs(a[across] + b[across])) > 0.025 * perimeter:
            continue
        necks = [corners[i - 2] - tip, corners[(i + 2) % len(corners)] - tip]
        if all(
            abs(neck[axis] - arm[axis]) < 0.015 * perimeter
            and abs(neck[across]) < 0.80 * abs(arm[across])
            for arm, neck in zip((a, b), necks)
        ):
            return True
    return False


def _dense_ink_patch(crop):
    # Carbon copies have pinholes. All nine interior tiles must still be dark,
    # so an L-shaped or stepped mask keeps its individual bands.
    h, w = crop.shape
    inset_x, inset_y = max(1, w // 20), max(1, h // 20)
    interior = crop[inset_y:-inset_y, inset_x:-inset_x]
    if min(interior.shape) < 6:
        return False
    return all(
        np.mean(tile != 0) >= 0.74
        for strip in np.array_split(interior, 3)
        for tile in np.array_split(strip, 3, axis=1)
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
    # First look for release markings beside the actual outline.
    code = re.compile(r"(?:NR|\(?b\)?\(?[1-9]\)?|[)X(]\(?[1-9]\))", re.IGNORECASE)
    labels = [
        (word.x, word.y + word.height / 2, word.height / 2)
        for word in words
        if code.fullmatch(word.text) and (word.x > 0.83 or word.x < 0.16)
    ]
    # Release codes can also be printed directly beside an outline in a column.
    nearby_codes = [
        word
        for word in words
        if re.fullmatch(r"\(b\)\([1-9]\)", word.text, re.IGNORECASE)
    ]
    ink = np.uint8(gray < 242) * 255
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    masks = []
    checked_margin = False
    checked_repeats = False
    regions = list(_outline_regions(gray, closed))
    for index, x, y, w, h, bands in regions:
        bounds = (x, y, w, h)
        if (
            not _has_outline_label(bounds, gray.shape, labels, nearby_codes)
            and not checked_margin
        ):
            checked_margin = True
            margin_x = int(0.88 * width)
            data = _read_margin(gray, margin_x)
            for i, token in enumerate(data["text"]):
                if code.fullmatch(token.strip(" ‘’")):
                    labels.append(_margin_position(data, i, margin_x, width, height))

            if any(
                re.fullmatch(r".{1,2}NR", token.strip(), re.IGNORECASE)
                for token in data["text"]
            ):
                outer_x = (margin_x + width) // 2
                outer = _read_margin(gray, outer_x)
                for i, token in enumerate(outer["text"]):
                    if token.strip().upper() == "NR":
                        labels.append(
                            _margin_position(outer, i, outer_x, width, height)
                        )
        if (
            not _has_outline_label(bounds, gray.shape, labels, nearby_codes)
            and not checked_repeats
        ):
            checked_repeats = True
            labels.extend(_additional_release_labels(gray, words, code))
    unlabelled = (
        _scan_cutouts(gray, words, regions) if not (labels or nearby_codes) else set()
    )
    if unlabelled:
        for region in _slanted_cutouts(gray, regions):
            regions.append(region)
            unlabelled.add(region[0])
    for index, x, y, w, h, bands in regions:
        bounds = (x, y, w, h)
        if index not in unlabelled and not _has_outline_label(
            bounds, gray.shape, labels, nearby_codes
        ):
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


def _slanted_cutouts(gray, existing):
    """Pair short upright sides and verify both sloping rules and a blank interior."""
    height, width = gray.shape
    ink = np.uint8(gray < 248)
    lines = cv2.createLineSegmentDetector().detect(ink * 255)[0]
    if lines is None:
        return
    sides = []
    for x, y, r, b in lines[:, 0, :]:
        if y > b:
            x, y, r, b = r, b, x, y
        if 0.006 * height <= b - y <= 0.14 * height and abs(r - x) <= max(
            2, 0.05 * (b - y)
        ):
            sides.append((round(y), round(b), round((x + r) / 2)))
    sides.sort()
    occupied = [
        (x + l, y + t, x + r, y + b)
        for _, x, y, _, _, bands in existing
        for l, t, r, b in bands
    ]
    near = cv2.dilate(ink, np.ones((7, 1), np.uint8))
    skew = max(4, round(width * 0.008))
    for i, (top, bottom, side) in enumerate(sides):
        for j in range(i + 1, len(sides)):
            other_top, other_bottom, other_side = sides[j]
            if other_top - top > skew:
                break
            if abs(other_bottom - bottom) > skew:
                continue
            left, right = sorted((side, other_side))
            w = right - left
            if not 0.08 * width <= w <= 0.85 * width:
                continue
            y, b = max(top, other_top), min(bottom, other_bottom)
            h = b - y
            if h < height * 0.006 or h > w / 1.5:
                continue
            if any(
                max(0, min(right, r) - max(left, l)) * max(0, min(b, bb) - max(y, t))
                > 0.20 * min(w * h, (r - l) * (bb - t))
                for l, t, r, bb in occupied
            ):
                continue
            # Line segments often end just inside a corner.
            xs = np.arange(left + 2, right - 1)
            steps = (xs - side) / (other_side - side)
            if any(
                near[np.rint(a + (z - a) * steps).astype(int), xs].mean() < 0.77
                for a, z in ((top, other_top), (bottom, other_bottom))
            ):
                continue
            core = gray[y + 2 : b - 2, left + 3 : right - 3]
            if not core.size or np.mean(core < 200) > 0.008:
                continue
            occupied.append((left, y, right, b))
            yield f"rules-{i}-{j}", left, y, w, h, [(0, 0, w, h)]


def _scan_cutouts(gray, words, regions):
    """Recognize pasted white strips on a released photostat without margin codes."""
    height, width = gray.shape
    # The scan may be skewed by a few pixels. Measure support along the
    # outside of the fitted shape, including both arms of a stepped cutout.
    radius = max(2, round(min(height, width) * 0.0035))
    nearby_ink = cv2.dilate(
        np.uint8(gray < 250), np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    )
    candidates = {}
    for index, x, y, w, h, bands in regions:
        if w < 0.065 * width or w < h or h > 0.6 * height:
            continue
        shape = np.zeros((h, w), np.uint8)
        for l, t, r, b in bands:
            shape[t:b, l:r] = 1
        rows = np.flatnonzero(shape.any(axis=1))
        cols = np.flatnonzero(shape.any(axis=0))
        support = nearby_ink[y : y + h, x : x + w]
        edges = (
            support[rows, shape[rows].argmax(axis=1)],
            support[rows, w - 1 - shape[rows, ::-1].argmax(axis=1)],
            support[shape[:, cols].argmax(axis=0), cols],
            support[h - 1 - shape[::-1, cols].argmax(axis=0), cols],
        )
        if any(edge.mean() < 0.72 for edge in edges):
            # On skewed single rectangles the band fit is inset from one edge.
            hull_edges = (support[0], support[-1], support[:, 0], support[:, -1])
            if len(bands) != 1 or any(edge.mean() < 0.65 for edge in hull_edges):
                continue
        inset = max(2, min(h, w) // 9)
        core = cv2.erode(
            shape,
            np.ones((2 * inset + 1, 2 * inset + 1), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        interior = gray[y : y + h, x : x + w][core != 0]
        if not interior.size or np.mean(interior < 175) > 0.016:
            continue
        candidates[index] = (x / width, y / height, w / width, h / height)

    if not candidates:
        return set()
    text = " ".join(word.text for word in words).casefold()
    if re.search(
        r"\b(signature|initial here|questionnaire|check box|fill in|application form)\b",
        text,
    ):
        return set()
    # Blank form cells repeat both column edges across successive rows.
    # Suppress the whole grid, including cells with missing or unreadable labels.
    boxes = list(candidates.values())
    for x, y, w, h in boxes:
        in_column = any(
            abs(x - xx) < 0.008 and abs(w - ww) < 0.012 and 0 < yy - y <= h + 0.012
            for xx, yy, ww, hh in boxes
        )
        in_row = any(
            abs(y - yy) < 0.008 and abs(h - hh) < 0.012 and 0 < xx - x <= w + 0.012
            for xx, yy, ww, hh in boxes
        )
        if in_column and in_row:
            return set()

    # On some copies the release notice is illegible. The same narrow insert
    # at both running classifications provides independent geometric evidence.
    running_pair = any(
        y < 0.16
        and yy > 0.78
        and abs(x - xx) < 0.035
        and abs(w - ww) < 0.04
        and max(h, hh) < 0.065
        for x, y, w, h in boxes
        for xx, yy, ww, hh in boxes
    )
    release = re.search(r"p+roved for.{0,5}release|3\.3\(b\)", text)
    rails = np.mean(gray < 110, axis=0)
    framed = max(rails[: width // 6].max(), rails[-width // 6 :].max()) > 0.6
    # Staggered short strips across consecutive lines interrupt prose even
    # when there is no readable stamp on this particular scanned page.
    wraps = any(
        0 < yy - y < 2.1 * max(h, hh)
        and abs(x - xx) > 0.12
        and max(h, hh) < 0.035
        and min(w, ww) > 0.10
        for x, y, w, h in boxes
        for xx, yy, ww, hh in boxes
    )
    if not (
        release
        or (framed and wraps)
        or (running_pair and (framed or "classified" in text))
    ):
        return set()
    # Require other evidence of a scanned release. A release stamp by itself
    # on an ordinary form is insufficient to turn its fields into redactions.
    repeated_release = len(re.findall(r"for.{0,5}release", text)) >= 2
    if not repeated_release and re.search(r"for.{0,5}release", text):
        repeated_release = bool(re.search(r"\bapproved for releas\b", text))
    if not (framed or running_pair or wraps or repeated_release):
        return set()
    return set(candidates)


def _has_outline_label(bounds, shape, labels, nearby_codes):
    x, y, w, h = bounds
    height, width = shape

    def aligned(lx, ly, half_height):
        # A margin stamp can interrupt the top corner of the box itself.
        px, py = lx * width, ly * height
        tolerance = max(h * 0.10, min(half_height * height, height * 0.01))
        if y - tolerance <= py <= y + h + tolerance and (px >= x + w - 2 or px < x):
            return True
        edge_distance = min(abs(px - x), abs(px - (x + w)))
        return (
            edge_distance <= width * 0.075
            or (w > width * 0.5 and (lx > 0.85 or lx < 0.15))
        ) and min(abs(py - y), abs(py - (y + h))) <= height * 0.018

    return any(aligned(*pos) for pos in labels) or any(
        aligned(word.x, word.y + word.height / 2, word.height / 2)
        and min(
            abs((word.x + word.width) * width - x),
            abs(word.x * width - (x + w)),
        )
        <= width * 0.04
        for word in nearby_codes
    )


def _additional_release_labels(gray, words, code):
    # A hatched frame can obscure one copy of a repeated printed stamp.
    # Use a legible copy on this page as a template inside the same margin.
    height, width = gray.shape
    labels = []
    stamps = []
    for word in words:
        if (word.x > 0.83 or word.x < 0.16) and code.fullmatch(word.text):
            stamps.append(
                tuple(
                    round(n)
                    for n in (
                        word.x * width,
                        word.y * height,
                        word.width * width,
                        word.height * height,
                    )
                )
            )
    for left, right, scale in (
        (0.0, 0.15, 1),
        (0.87, 1.0, 1),
        (0.84, 1.0, 1.5),
        (0.92, 1.0, 1),
    ):
        offset = round(left * width)
        strip = gray[:, offset : round(right * width)]
        if strip.size == 0 or np.ptp(strip) < 15:
            continue
        if scale != 1:
            strip = cv2.resize(strip, None, fx=scale, fy=scale)
        data = _read_margin(strip, 0)
        tokens = data["text"]
        for i, token in enumerate(tokens):
            if token.lower() == "(b)" and i + 1 < len(tokens):
                gap = data["left"][i + 1] - (data["left"][i] + data["width"][i])
                dy = abs(data["top"][i + 1] - data["top"][i])
                if -2 <= gap <= data["height"][i] and dy < data["height"][i] / 2:
                    token += tokens[i + 1]

            token = token.strip(" ‘’,")
            if not code.fullmatch(token) and not re.search(
                r"\(b\)\([1-9]\)$", token, re.IGNORECASE
            ):
                continue
            x, y, w, h = (
                round(data[key][i] / scale)
                for key in ("left", "top", "width", "height")
            )
            labels.append(
                ((offset + x) / width, (y + h / 2) / height, h / (2 * height))
            )
            stamps.append((offset + x, y, w, h))
    for x, y, w, h in set(stamps):
        if not (
            5 <= h <= height * 0.04
            and h <= w <= h * 5
            and x + w <= width
            and y + h <= height
        ):
            continue
        stamp = gray[y : y + h, x : x + w]
        if np.std(stamp) < 35:
            continue
        # Require a close visual match to the known release marker on this
        # page. Confining it to the same column excludes body-text matches.
        radius = 2 * h
        start = max(0, x - radius)
        column = gray[:, start : min(width, x + w + radius)]
        scores = cv2.matchTemplate(column, stamp, cv2.TM_CCOEFF_NORMED)
        maxima = cv2.dilate(scores, np.ones((h, w), np.uint8))
        ys, xs = np.where((scores >= 0.84) & (scores == maxima))
        labels.extend(
            ((start + px) / width, (py + h / 2) / height, h / (2 * height))
            for py, px in zip(ys, xs, strict=True)
        )
    return set(labels)


def _interrupted_rectangles(ink):
    """Find four supported sides even when a release stamp opens a corner."""
    height, width = ink.shape
    lines = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, np.ones((1, max(3, round(width * 0.14))), np.uint8)
    )
    stats = cv2.connectedComponentsWithStats(lines)[2]
    rules = sorted(
        (y + h // 2, x, x + w)
        for x, y, w, h, _ in stats[1:].tolist()
        if h <= max(3, height * 0.004)
    )
    if len(rules) < 2:
        return
    # Cumulative ink per column lets each pair check its vertical sides
    # without rescanning the page. Use a slim tolerance for a skewed edge.
    columns = np.uint8(ink != 0)
    totals = cv2.integral(columns, sdepth=cv2.CV_32S)
    for i, (top, left1, right1) in enumerate(rules):
        for bottom, left2, right2 in rules[i + 1 :]:
            h = bottom - top
            if (
                h < 0.08 * height
                or max(abs(left1 - left2), abs(right1 - right2)) > 0.14 * width
            ):
                continue
            profile = np.diff(totals[bottom] - totals[top])

            left = _vertical_edge(profile, h, left1, left2, 1)
            right = _vertical_edge(profile, h, right1, right2, -1)
            if left is None or right is None or right - left < width * 0.14:
                continue
            w = right - left
            if (
                min(
                    min(right, r1) - max(left, l1)
                    for l1, r1 in [(left1, right1), (left2, right2)]
                )
                < w * 0.72
            ):
                continue
            # Reject enclosing frames and combinations of adjacent boxes.
            inside = ink[top + 3 : bottom - 2, left + 3 : right - 2]
            if inside.size == 0 or np.count_nonzero(inside) > 0.006 * inside.size:
                continue
            if (
                np.any(inside, axis=0).mean() > 0.75
                or np.any(inside, axis=1).mean() > 0.8
            ):
                continue
            yield top, left, w, h


def _vertical_edge(profile, h, end1, end2, direction):
    width = len(profile)
    first = max(1, min(end1, end2) - round(width * 0.028))
    last = min(width - 1, max(end1, end2) + round(width * 0.028))
    offsets = np.arange(first, last)
    baseline = np.clip(offsets + direction * 4, 0, width - 1)
    valid = offsets[(profile[offsets] >= 0.72 * h) & (profile[baseline] < 0.08 * h)]
    if not valid.size:
        return None
    # The inward face of a frame can supply the fourth side.
    return int(valid[-1] if direction == 1 else valid[0])


def _outline_regions(gray: np.ndarray, closed: np.ndarray):
    accepted = []
    faint = np.uint8(gray < 250) * 255
    gap = max(3, round(min(gray.shape) * 0.006) | 1)
    sealed = cv2.morphologyEx(faint, cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8))
    interrupted = (
        (index, x, y, w, h, [(0, 0, w, h)])
        for index, (y, x, w, h) in enumerate(_interrupted_rectangles(faint))
    )
    for stage, regions in enumerate(
        (_enclosed_regions(closed), _enclosed_regions(sealed), interrupted)
    ):
        for index, x, y, w, h, bands in regions:
            if stage == 1:
                # Closing a gap can also close the spaces between letters.
                # Repaired bands must have room for a genuine blank interior.
                bands = [
                    (l, t, r, b) for l, t, r, b in bands if min(r - l, b - t) >= 2 * gap
                ]
                if not bands or any(
                    np.mean(gray[y + t + 2 : y + b - 2, x + l + 2 : x + r - 2] < 180)
                    > 0.008
                    for l, t, r, b in bands
                ):
                    continue
            bounds = [(x + l, y + t, x + r, y + b) for l, t, r, b in bands]
            if stage and any(
                max(0, min(r, rr) - max(l, ll)) * max(0, min(b, bb) - max(t, tt))
                > 0.2 * min((r - l) * (b - t), (rr - ll) * (bb - tt))
                for l, t, r, b in bounds
                for ll, tt, rr, bb in accepted
            ):
                continue
            yield f"s{stage}-{index}" if stage else index, x, y, w, h, bands
            accepted.extend(bounds)


def _enclosed_regions(closed: np.ndarray):
    height, width = closed.shape
    _, components, stats, _ = cv2.connectedComponentsWithStats(
        255 - closed, connectivity=4
    )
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
        region = components[y : y + h, x : x + w] == index
        bands = _outline_bands(region, area, height)
        if not bands and w > width * 0.06 and h > height * 0.02 and area < 0.90 * w * h:
            # A U-shaped cutout can have two disjoint spans in one row.
            # Vertical strips preserve both arms and leave the middle clickable
            # only when it is genuinely covered.
            bands = [
                (top, lo, bottom, hi)
                for lo, top, hi, bottom in _outline_bands(region.T, area, width)
            ]
        if bands:
            yield index, x, y, w, h, bands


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
        data["height"][index] / (2 * height),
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
    crop: np.ndarray | None = None,
) -> list[tuple[int, int, int, int]]:
    page_width = binary.shape[1]
    minimum_run = max(1, int(np.ceil(page_width * 0.02)))
    maximum_hole = max(1, round(page_width * 0.01))
    crop = (binary[y : y + height, x : x + width] if crop is None else crop) > 0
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
            # An arrowhead tapers continuously; stacking its scan lines
            # into a bounding rectangle would manufacture a dark passage.
            widths = [row[index][1] - row[index][0] for row in band_rows]
            if len(set(widths)) >= 5 and abs(widths[-1] - widths[0]) > 0.38 * max(
                widths
            ):
                trend = np.diff(widths) * np.sign(widths[-1] - widths[0])
                if np.mean(trend >= 0) >= 0.88 and np.mean(trend > 0) >= 0.45:
                    continue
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
