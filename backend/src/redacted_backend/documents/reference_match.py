from collections import Counter
from pathlib import Path
from typing import Literal
import unicodedata

import cv2
import numpy as np
import pymupdf
from PIL import Image
from pydantic import BaseModel

from redacted_backend.documents.extract import extract_visible_words
from redacted_backend.documents.masks import discover_candidate_masks
from redacted_backend.domain.passages import PassageRect
from redacted_backend.domain.visible_examples import PageWord


class ReferenceMatch(BaseModel):
    status: Literal["candidate", "needs_review", "still_redacted"]
    page: int | None = None
    text: str | None = None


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
    left, top = corners.min(axis=0)
    right, bottom = corners.max(axis=0)
    with pymupdf.open(path) as pdf:
        raster = pdf[page.page_number - 1].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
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
    return ReferenceMatch(status="candidate", page=page.page_number, text=text)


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
