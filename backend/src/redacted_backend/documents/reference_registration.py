from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache

import cv2
import numpy as np
import pymupdf

from redacted_backend.domain.passages import PassageRect


Bounds = tuple[float, float, float, float]


@dataclass
class RegisteredPage:
    page: int
    transform: np.ndarray
    original: np.ndarray
    reference: np.ndarray
    visible: np.ndarray

    def project(self, rect: PassageRect) -> Bounds:
        height, width = self.original.shape
        ref_height, ref_width = self.reference.shape
        x, y = rect.x * width, rect.y * height
        right, bottom = x + rect.width * width, y + rect.height * height
        corners = np.array([[x, y, 1], [right, y, 1], [x, bottom, 1], [right, bottom, 1]])
        projected = corners @ self.transform.T / np.array([ref_width, ref_height])
        left, top = projected.min(axis=0)
        right, bottom = projected.max(axis=0)
        return float(left), float(top), float(right), float(bottom)

    def has_distributed_body_evidence(self) -> bool:
        # Similar headers on consecutive pages can support a false transform.
        # Require corroborating visible ink in multiple parts of the page body.
        h, w = self.original.shape
        verified_rows = set()
        verified_cols = set()
        for row in range(4):
            for col in range(3):
                area = np.s_[int(h * (.16 + row * .17)):int(h * (.33 + row * .17)),
                             int(w * (.10 + col * .26)):int(w * (.36 + col * .26))]
                visible = self.visible[area]
                original = self.original[area]
                if np.count_nonzero((original < 155) & (visible > 0)) < 120:
                    continue
                if _same_ink(original, self._aligned[area], visible):
                    verified_rows.add(row)
                    verified_cols.add(col)
        return len(verified_rows) >= 2 and len(verified_cols) >= 2

    def matches_block_neighbor(self, rect: PassageRect) -> bool:
        """Check several separated patches of printed body text beside a large mask."""
        if rect.width < .45 or rect.height < .12:
            return False
        h, w = self.original.shape
        tw, th = round(.12 * w), round(.025 * h)
        pad = max(2, round(.005 * w))
        for edge, direction in ((rect.y, -1), (rect.y + rect.height, 1)):
            supported_rows = 0
            for row in range(2):
                matching_columns = 0
                y = round(h * (edge + direction * (.012 + row * .04)))
                if direction < 0:
                    y -= th
                if y < max(pad, .12 * h) or y + th > min(h - pad, .90 * h):
                    continue
                for fraction in (.18, .42, .66):
                    x = round(w * (rect.x + rect.width * fraction))
                    if x < pad or x + tw + pad > w:
                        continue
                    area = np.s_[y:y + th, x:x + tw]
                    patch = self.original[area]
                    ink = (patch < 155).astype(np.uint8)
                    # Exclude covered patches, blank space, and isolated ruling lines.
                    if not self.visible[area].all() or cv2.connectedComponents(ink)[0] < 9:
                        continue
                    search = self._aligned[y-pad:y+th+pad, x-pad:x+tw+pad]
                    if cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED).max() >= .78:
                        matching_columns += 1
                if matching_columns >= 2:
                    supported_rows += 1
            if supported_rows == 2:
                return True
        return False

    def align_scan_line(self, rect: PassageRect) -> "RegisteredPage | None":
        """Recover a displaced scan line using independent print on both sides."""
        h, w = self.original.shape
        if rect.height > .07 or rect.width > .65:
            return None
        top, bottom = round(rect.y * h), round((rect.y + rect.height) * h)
        pad = max(4, round(.024 * w))
        span = round(.085 * w)
        left, right = round(rect.x * w), round((rect.x + rect.width) * w)
        offsets = []
        maps = []
        ambiguous = False
        for start, end in ((left - span - 4, left - 4), (right + 4, right + 4 + span)):
            if start < pad or end + pad > w or top < pad or bottom + pad > h or bottom <= top:
                return None
            patch = self.original[top:bottom, start:end]
            if not self.visible[top:bottom, start:end].all():
                return None
            ink = (patch < 155).astype(np.uint8)
            if cv2.connectedComponents(ink)[0] < 4 or ink.sum() < 20:
                return None
            search = self._aligned[top-pad:bottom+pad, start-pad:end+pad]
            scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (x, y) = cv2.minMaxLoc(scores)
            if peak < .82:
                return None
            maps.append(scores)
            runners = scores.copy()
            runners[max(0, y-3):y+4, max(0, x-3):x+4] = -1
            ambiguous |= runners.max() >= peak - .08
            offsets.append(np.array([x-pad, y-pad]))
        if ambiguous:
            # Repeated words on one side can have several equally good
            # locations. Require a unique shift supported by BOTH sides.
            shared = np.minimum(maps[0], maps[1])
            _, peak, _, (x, y) = cv2.minMaxLoc(shared)
            if peak < .82 or any(scores.max() - scores[y, x] > .04 for scores in maps):
                return None
            shared[max(0, y-3):y+4, max(0, x-3):x+4] = -1
            if shared.max() >= peak - .08 or not self._matching_page_margins(rect):
                return None
            displacement = np.array([x-pad, y-pad])
        else:
            if np.max(np.abs(offsets[0] - offsets[1])) > 2:
                return None
            displacement = np.mean(offsets, axis=0)
        transform = self.transform.copy()
        transform[:, 2] += self.transform[:, :2] @ displacement
        return replace(self, transform=transform)

    def _matching_page_margins(self, rect: PassageRect) -> bool:
        # Distribution lists and forms can recur verbatim in different issues.
        # For ambiguous lines, also require independent visible print at both ends.
        h, _ = self.original.shape
        for start, end in ((0, .10), (.90, 1.0)):
            if rect.y < end and rect.y + rect.height > start:
                return False
            band = slice(int(start*h), int(end*h))
            visible = self.visible[band] != 0
            left = self.original[band][visible]
            right = self._aligned[band][visible]
            if min(np.count_nonzero(left < 155), np.count_nonzero(right < 155)) < 80:
                return False
            if min(left.std(), right.std()) < 1 or np.corrcoef(left, right)[0, 1] < .90:
                return False
        return True

    def corroborates(self, rect: PassageRect) -> bool:
        return self.corroborates_edges(rect, rect)

    @cached_property
    def _aligned(self) -> np.ndarray:
        height, width = self.original.shape
        return cv2.warpAffine(
            self.reference, self.transform, (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=255,
        )

    def corroborates_edges(self, first: PassageRect, last: PassageRect) -> bool:
        height, width = self.original.shape
        start_x, start_y = round(first.x * width), round(first.y * height)
        end_x = round((last.x + last.width) * width)
        end_y = round((last.y + last.height) * height)
        start_right = round((first.x + first.width) * width)
        start_bottom = round((first.y + first.height) * height)
        end_left, end_top = round(last.x * width), round(last.y * height)
        margin = round(width * 0.09)
        vertical = max(12, round(height * 0.025))
        strips = [
            (start_x - margin, start_y - 2, start_x - 2, start_bottom + 2),
            (end_x + 2, end_top - 2, end_x + margin, end_y + 2),
            (start_x - margin // 2, start_y - vertical, start_right + margin // 2, start_y - 2),
            (end_left - margin // 2, end_y + 2, end_x + margin // 2, end_y + vertical),
        ]
        matches = 0
        horizontal_ink = False
        horizontal_match = False
        for index, (left, top, right, bottom) in enumerate(strips):
            if right <= 0 or bottom <= 0 or left >= width or top >= height:
                continue
            area = np.s_[max(0, top):min(height, bottom), max(0, left):min(width, right)]
            original, visible = self.original[area], self.visible[area]
            agrees = _same_ink(original, self._aligned[area], visible)
            if index < 2:
                horizontal_ink |= np.count_nonzero((original < 155) & (visible > 0)) >= 20
                horizontal_match |= agrees
            matches += agrees
        return matches >= 2 and (horizontal_match or not horizontal_ink)


class ReferenceRegistration:
    """Locate the same scanned page with evidence outside the source redactions."""

    def __init__(self, reference: pymupdf.Document, *, fine: bool = False):
        self._fine = fine
        self.reference = reference
        self._features = cv2.SIFT_create(nfeatures=3200 if fine else 1200)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        self._reference_features = lru_cache(maxsize=24)(self._render_reference)

    def identify(
        self, original: pymupdf.Page, redactions: Sequence[PassageRect],
        candidates: Sequence[int],
    ) -> RegisteredPage | None:
        earlier = _render(original, self._fine)
        height, width = earlier.shape
        visible = np.full_like(earlier, 255)
        for rect in redactions:
            cv2.rectangle(
                visible,
                (round(rect.x * width) - 3, round(rect.y * height) - 3),
                (round((rect.x + rect.width) * width) + 3, round((rect.y + rect.height) * height) + 3),
                0, -1,
            )
        source, descriptors = self._features.detectAndCompute(earlier, visible)
        if descriptors is None:
            return None
        fits = []
        for page_number in dict.fromkeys(candidates):
            later, target, other = self._reference_features(page_number)
            if other is None or len(other) < 2:
                continue
            mutual = [
                (source[one.queryIdx].pt, target[one.trainIdx].pt)
                for pair in self._matcher.knnMatch(descriptors, other, k=2)
                if len(pair) == 2
                for one, two in [pair] if one.distance < 0.72 * two.distance
            ]
            if len(mutual) < 8:
                continue
            original_points, reference_points = np.asarray(mutual, dtype=np.float32).transpose(1, 0, 2)
            matrix, inliers = cv2.estimateAffine2D(
                np.ascontiguousarray(original_points), np.ascontiguousarray(reference_points),
                method=cv2.RANSAC, ransacReprojThreshold=3.0,
            )
            if matrix is None or inliers is None or np.linalg.det(matrix[:, :2]) <= 0:
                continue
            supported = inliers.ravel().astype(bool)
            points = original_points[supported]
            if len(points) < 4:
                continue
            spread = float(np.prod(np.ptp(points, axis=0) / [width, height]))
            fits.append((len(points), spread, len(points) / len(mutual), page_number, matrix, later))
        if not fits:
            return None
        fits.sort(key=lambda entry: entry[0], reverse=True)
        count, spread, ratio, page, transform, later = fits[0]
        if (count >= 12 and spread >= .12 and ratio >= (.25 if count >= 30 else .40)
                and (len(fits) == 1 or count - fits[1][0] >= max(5, count * .20))):
            registered = RegisteredPage(page, transform, earlier, later, visible)
            if not self._fine or registered.has_distributed_body_evidence():
                return registered
        if self._fine:
            confirmed = []
            for count, spread, ratio, page, transform, later in fits:
                if count < 12 or spread < .12 or ratio < .25:
                    continue
                candidate = RegisteredPage(page, transform, earlier, later, visible)
                if any(candidate.matches_block_neighbor(rect) for rect in redactions):
                    confirmed.append(candidate)
                    if len(confirmed) > 1:
                        return None
            if confirmed:
                return confirmed[0]
        return None

    def _render_reference(self, page_number: int):
        gray = _render(self.reference[page_number - 1], self._fine)
        points, descriptors = self._features.detectAndCompute(gray, None)
        return gray, points, descriptors


def _render(page: pymupdf.Page, fine: bool) -> np.ndarray:
    scale = min((150 if fine else 105) / 72, (2300 if fine else 1800) / max(page.rect.width, page.rect.height))
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csGRAY)
    return np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width)


def _same_ink(original: np.ndarray, reference: np.ndarray, visible: np.ndarray) -> bool:
    source_ink = ((original < 155) & (visible > 0)).astype(np.uint8)
    reference_ink = ((reference < 155) & (visible > 0)).astype(np.uint8)
    source_count, reference_count = int(source_ink.sum()), int(reference_ink.sum())
    if min(source_count, reference_count) < 20:
        return False
    kernel = np.ones((3, 3), dtype=np.uint8)
    source_overlap = np.count_nonzero(source_ink & cv2.dilate(reference_ink, kernel))
    reference_overlap = np.count_nonzero(reference_ink & cv2.dilate(source_ink, kernel))
    return source_overlap / source_count >= 0.74 and reference_overlap / reference_count >= 0.74
