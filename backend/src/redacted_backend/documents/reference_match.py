import math
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pymupdf
import pytesseract
from PIL import Image
from pydantic import BaseModel

from redacted_backend.documents.extract import _has_page_scan, extract_visible_words
from redacted_backend.documents.masks import _visual_lines, discover_candidate_masks
from redacted_backend.domain.passages import PassageRect
from redacted_backend.domain.visible_examples import PageWord


class ReferenceMatch(BaseModel):
    status: Literal["candidate", "needs_review", "still_redacted"]
    page: int | None = None
    text: str | None = None


Bounds = tuple[float, float, float, float]
Context = tuple[str, ...]


def match_reference(
    path: Path, source_words: list[PageWord], rects: list[PassageRect]
) -> ReferenceMatch:
    # Old saved predictions may join multiple spans. Ask for review rather than
    # guessing which of those spans the prediction is attached to.
    if len(rects) != 1 or rects[0].height < 0.006 or rects[0].width < 0.012:
        return ReferenceMatch(status="needs_review")
    source = _anchors(source_words)
    options = []
    for page in extract_visible_words(path):
        reference = _anchors(page.words)
        common = source.keys() & reference.keys()
        if len(common) >= 8:
            score = 2 * len(common) / (len(source) + len(reference))
            if score >= 0.40:
                options.append((score, page, reference, common))
    options.sort(key=lambda entry: entry[0], reverse=True)
    if not options or (len(options) > 1 and options[0][0] - options[1][0] < 0.05):
        return ReferenceMatch(status="needs_review")
    _, page, reference, common = options[0]
    ordered = sorted(common)
    original = np.float32([_center(source[key]) for key in ordered])
    matched = np.float32([_center(reference[key]) for key in ordered])
    transform, inliers = cv2.estimateAffine2D(
        original, matched, method=cv2.RANSAC, ransacReprojThreshold=0.008,
    )
    unresolved = ReferenceMatch(status="needs_review", page=page.page_number)
    if transform is None or inliers is None or np.count_nonzero(inliers) < 8:
        return unresolved
    if not 0.6 < float(np.linalg.det(transform[:, :2])) < 1.6:
        return unresolved

    rect = rects[0]
    target_center = np.array([rect.x + rect.width / 2, rect.y + rect.height / 2])
    nearest = np.linalg.norm(original[inliers.ravel() > 0] - target_center, axis=1)
    if not np.any(nearest < 0.18):
        return unresolved
    corners = np.float32([
        [rect.x, rect.y, 1], [rect.x + rect.width, rect.y, 1],
        [rect.x, rect.y + rect.height, 1], [rect.x + rect.width, rect.y + rect.height, 1],
    ]) @ transform.T
    left, top = (float(value) for value in corners.min(axis=0))
    right, bottom = (float(value) for value in corners.max(axis=0))
    projected = (left, top, right, bottom)
    source_box = (rect.x, rect.y, rect.x + rect.width, rect.y + rect.height)
    if not _corroborates_target(source_words, source_box, page.words, projected):
        return unresolved

    with pymupdf.open(path) as pdf:
        pdf_page = pdf[page.page_number - 1]
        scanned = _has_page_scan(pdf_page)
        raster = pdf_page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
        image = Image.frombytes("RGB", (raster.width, raster.height), raster.samples)
    masks = discover_candidate_masks(image, page.words, page_number=page.page_number)
    if any(
        mask.confirmed and _overlap(mask.rect, left, top, right, bottom) > 0.12
        for mask in masks.masks
    ):
        return ReferenceMatch(status="still_redacted", page=page.page_number)
    words = [
        word for word in page.words
        if left <= _center(word)[0] <= right and top <= _center(word)[1] <= bottom
    ]
    words.sort(key=lambda word: (word.block_id, word.line_id, word.x))
    text = " ".join(word.text for word in words)
    if not text or len(text) > 4_000:
        return unresolved
    if scanned and len(words) <= 3 and any(char.isdecimal() for char in text):
        if not _scan_confirms_identifier(image, projected, text):
            return unresolved
    return ReferenceMatch(status="candidate", page=page.page_number, text=text)


def _corroborates_target(
    source: list[PageWord], original: Bounds, reference: list[PageWord], projected: Bounds,
) -> bool:
    before, after = _flanks(source, original)
    ref_before, ref_after = _flanks(reference, projected)
    if (before or after) and (not before or before == ref_before) and (
        not after or after == ref_after
    ):
        return _unique_line_context(reference, before, after)

    # Some values are printed on a line of their own under a field label.
    if before and after:
        return False
    label = _field_label_above(source, original)
    return bool(label and label == _field_label_above(reference, projected))


def _flanks(words: list[PageWord], bounds: Bounds) -> tuple[Context, Context]:
    left, top, right, bottom = bounds
    row = sorted(
        (word for word in words if top <= _center(word)[1] <= bottom),
        key=lambda word: word.x,
    )
    before = [word for word in row if 0 <= left - (word.x + word.width) <= 0.12]
    after = [word for word in row if 0 <= word.x - right <= 0.12]
    return _word_keys(before)[-3:], _word_keys(after)[:3]


def _word_keys(words: list[PageWord]) -> Context:
    return tuple(filter(None, (_character_key(word.text) for word in words)))


def _character_key(text: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum()
    )


def _unique_line_context(words: list[PageWord], before: Context, after: Context) -> bool:
    count = 0
    for line in _visual_lines(words):
        tokens = _word_keys(sorted(line, key=lambda word: word.x))
        if not before or not after:
            phrase = before or after
            count += sum(tokens[i:i + len(phrase)] == phrase for i in range(len(tokens)))
        else:
            for i in range(len(tokens)):
                if tokens[i:i + len(before)] != before:
                    continue
                end = i + len(before)
                # The other side must be on this line, within a short span.
                count += sum(tokens[j:j + len(after)] == after for j in range(end, end + 13))
        if count > 1:
            return False
    return count == 1


def _field_label_above(words: list[PageWord], bounds: Bounds) -> Context:
    left, top, right, _bottom = bounds
    nearby = [
        word for word in words
        if 0 <= top - _center(word)[1] <= 0.08 and left - 0.22 <= word.x <= right
    ]
    for line in reversed(_visual_lines(nearby)):
        ordered = sorted(line, key=lambda word: word.x)
        for index, word in enumerate(ordered):
            if word.text.endswith(":") and index > 0:
                label = _word_keys(ordered[index - 1:index + 1])
                if len(label) == 2 and all(part.isalpha() for part in label):
                    return label if _unique_line_context(words, label, ()) else ()
    return ()


def _scan_confirms_identifier(image: Image.Image, bounds: Bounds, text: str) -> bool:
    left, top, right, bottom = bounds
    crop = image.crop((
        max(0, math.floor(left * image.width)),
        max(0, math.floor(top * image.height)),
        min(image.width, math.ceil(right * image.width)),
        min(image.height, math.ceil(bottom * image.height)),
    ))
    try:
        scanned_text = pytesseract.image_to_string(crop, config="--psm 7", timeout=4)
    except (RuntimeError, pytesseract.TesseractNotFoundError):
        return False
    return _character_key(scanned_text) == _character_key(text)


def _anchors(words: list[PageWord]) -> dict[str, PageWord]:
    clean = [
        ("".join(ch for ch in unicodedata.normalize("NFKC", w.text).casefold() if ch.isalpha()), w)
        for w in words
    ]
    counts = Counter(token for token, _ in clean)
    return {token: word for token, word in clean if len(token) >= 3 and counts[token] == 1}


def _center(word: PageWord) -> tuple[float, float]:
    return word.x + word.width / 2, word.y + word.height / 2


def _overlap(rect: PassageRect, left: float, top: float, right: float, bottom: float) -> float:
    width = max(0, min(right, rect.x + rect.width) - max(left, rect.x))
    height = max(0, min(bottom, rect.y + rect.height) - max(top, rect.y))
    return width * height / ((right - left) * (bottom - top))
