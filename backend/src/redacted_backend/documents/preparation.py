from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import numpy as np
import pymupdf
import pytesseract
from PIL import Image

from redacted_backend.documents.dates import (
    VisibleDateDetectionError,
    detect_visible_document_date,
)
from redacted_backend.documents.extract import extract_visible_words, read_image_words
from redacted_backend.documents.masks import discover_candidate_masks
from redacted_backend.documents.visible_example import (
    VisibleExampleError,
    build_visible_example,
)
from redacted_backend.domain.documents import DocumentRecord, VisibleDateEvidence
from redacted_backend.domain.passages import PassageRecord
from redacted_backend.domain.visible_examples import (
    MaskCandidate,
    MaskDiscovery,
    PageWords,
    VisibleDocument,
    VisibleExample,
)

PageImage = np.ndarray | Image.Image
Extractor = Callable[[Path], list[PageWords]]
Renderer = Callable[[Path], list[PageImage]]
Discoverer = Callable[..., MaskDiscovery]


class VisibleContextPreparationError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PreparedVisibleContext:
    example: VisibleExample
    confirmed_mask_count: int
    visible_word_count: int
    date_evidence: VisibleDateEvidence


def prepare_visible_context(
    pdf_path: Path,
    document: DocumentRecord,
    passages: list[PassageRecord],
    target_id: UUID,
    *,
    _extractor: Extractor = extract_visible_words,
    _renderer: Renderer | None = None,
    _discoverer: Discoverer = discover_candidate_masks,
) -> PreparedVisibleContext:
    return prepare_visible_contexts(
        pdf_path,
        document,
        passages,
        [target_id],
        _extractor=_extractor,
        _renderer=_renderer,
        _discoverer=_discoverer,
    )[0]


def prepare_visible_contexts(
    pdf_path: Path,
    document: DocumentRecord,
    passages: list[PassageRecord],
    target_ids: list[UUID],
    *,
    _extractor: Extractor = extract_visible_words,
    _renderer: Renderer | None = None,
    _discoverer: Discoverer = discover_candidate_masks,
) -> list[PreparedVisibleContext]:
    renderer = _renderer or render_page_images
    try:
        pages = _extractor(pdf_path)
        page_images = renderer(pdf_path)
        if len(pages) != len(page_images):
            raise VisibleContextPreparationError(
                "page_render_mismatch",
                "The extracted and rendered page counts do not match",
            )
        discoveries = [
            _discoverer(
                page_image,
                page.words,
                page_number=page.page_number,
            )
            for page, page_image in zip(pages, page_images, strict=True)
        ]
    except VisibleContextPreparationError:
        raise
    except pytesseract.TesseractNotFoundError as error:
        raise VisibleContextPreparationError(
            "ocr_unavailable",
            "OCR is unavailable for this document",
        ) from error
    except Exception as error:
        raise VisibleContextPreparationError(
            "pdf_processing_failed",
            "The PDF could not be processed safely",
        ) from error

    date_masks = _include_manual_passage_masks(discoveries, passages)
    try:
        date_evidence = _read_visible_date(pages, page_images, date_masks)
    except VisibleDateDetectionError as error:
        raise VisibleContextPreparationError(error.code, str(error)) from error
    except pytesseract.TesseractNotFoundError as error:
        raise VisibleContextPreparationError("ocr_unavailable", "OCR is unavailable") from error
    except pytesseract.TesseractError as error:
        raise VisibleContextPreparationError("pdf_processing_failed", "Date OCR failed") from error

    visible_document = VisibleDocument(
        id=document.id,
        visible_date=date_evidence.value,
        visible_date_precision=date_evidence.precision,
        pages=pages,
        mask_discoveries=discoveries,
    )
    confirmed_mask_count = sum(
        candidate.confirmed
        for discovery in discoveries
        for candidate in discovery.masks
    )
    prepared: list[PreparedVisibleContext] = []
    for target_id in target_ids:
        try:
            example = build_visible_example(visible_document, passages, target_id)
        except VisibleExampleError as error:
            raise VisibleContextPreparationError(error.code, str(error)) from error
        prepared.append(
            PreparedVisibleContext(
                example=example,
                confirmed_mask_count=confirmed_mask_count,
                visible_word_count=len(example.visible_words),
                date_evidence=date_evidence,
            )
        )
    return prepared


def _read_visible_date(
    pages: list[PageWords], images: list[PageImage], masks: list[MaskDiscovery]
) -> VisibleDateEvidence:
    try:
        return detect_visible_document_date(pages, masks)
    except VisibleDateDetectionError as error:
        if error.code != "visible_date_not_found":
            raise

    # A scan can have a readable printed date and a damaged embedded text layer.
    # Keep OCR scoped to date evidence and retain the original redaction masks.
    retry_pages = []
    for page, image in zip(pages, images, strict=True):
        if page.extraction_source == "embedded":
            raster = image if isinstance(image, Image.Image) else Image.fromarray(image)
            words = read_image_words(raster, page.page_number)
            page = page.model_copy(update={"words": words})
        retry_pages.append(page)
        if page.page_number == 1 and len(pages) > 1:
            try:
                return detect_visible_document_date(retry_pages, masks)
            except VisibleDateDetectionError as error:
                if error.code != "visible_date_not_found":
                    raise
    return detect_visible_document_date(retry_pages, masks)


def render_page_images(pdf_path: Path) -> list[Image.Image]:
    return list(iter_page_images(pdf_path))


def iter_page_images(pdf_path: Path) -> Iterator[Image.Image]:
    document = pymupdf.open(pdf_path)
    try:
        for page in document:
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
            yield Image.frombytes(
                "RGB",
                (pixmap.width, pixmap.height),
                pixmap.samples,
            )
    finally:
        document.close()


def _include_manual_passage_masks(
    discoveries: list[MaskDiscovery],
    passages: list[PassageRecord],
) -> list[MaskDiscovery]:
    manual_masks: dict[int, list[MaskCandidate]] = {}
    for passage in passages:
        for index, rect in enumerate(passage.rects):
            manual_masks.setdefault(passage.page_number, []).append(
                MaskCandidate(
                    id=f"manual-date-mask:{passage.id}:{index}",
                    page_number=passage.page_number,
                    rect=rect,
                    kind="manual",
                    confidence=1.0,
                    confirmed=True,
                )
            )
    return [
        discovery.model_copy(
            update={
                "masks": [
                    *discovery.masks,
                    *manual_masks.get(discovery.page_number, []),
                ]
            }
        )
        for discovery in discoveries
    ]
