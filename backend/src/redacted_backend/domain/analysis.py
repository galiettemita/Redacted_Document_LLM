from __future__ import annotations

from datetime import datetime
from decimal import ROUND_CEILING, Decimal
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class AnalysisStatus(StrEnum):
    BLOCKED = "blocked"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AnalysisStage(StrEnum):
    READINESS = "readiness"
    QUERY = "query"
    RETRIEVAL = "retrieval"
    PREDICTION = "prediction"
    COMPLETE = "complete"


class PredictionBasis(StrEnum):
    MODEL_ONLY_V1 = "model_only_v1"
    BEST_AVAILABLE_FOIARCHIVE_BM25_V1 = "best_available_foiarchive_bm25_v1"
    BEST_AVAILABLE_FOIARCHIVE_V1 = "best_available_foiarchive_v1"
    PAPER_EXACT_V1 = "paper_exact_v1"


class AnalysisBlocker(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    component: str = Field(min_length=1)
    detail: str = Field(min_length=1)


class AnalysisJobRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    id: UUID
    passage_id: UUID
    document_id: UUID
    passage_revision: int = Field(ge=1)
    prediction_basis: PredictionBasis
    status: AnalysisStatus
    stage: AnalysisStage
    blockers: list[AnalysisBlocker]
    error_code: str | None
    error_detail: str | None
    created_at: datetime
    updated_at: datetime


class DocumentAnalysisScheduleResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: UUID
    accepted_jobs: list[AnalysisJobRecord]
    deferred_passage_ids: list[UUID]
    blockers: list[AnalysisBlocker]


class DocumentAnalysisState(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: UUID
    jobs: list[AnalysisJobRecord]
    staged_prediction_retryable: bool


class AnalysisEventRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", from_attributes=True)

    id: int = Field(ge=1)
    job_id: UUID
    document_id: UUID
    passage_id: UUID
    sequence: int = Field(ge=1)
    event_type: str = Field(min_length=1)
    payload: dict[str, Any]
    created_at: datetime


def staged_document_prediction_limit(
    passage_count: int,
    target_fraction: Decimal,
    maximum: int | None,
) -> int:
    if passage_count <= 0:
        return 0
    if target_fraction <= 0 or target_fraction > 1:
        raise ValueError("target_fraction must be greater than zero and at most one")
    if maximum is not None and maximum < 1:
        raise ValueError("maximum must be positive")
    proportional = int(
        (Decimal(passage_count) * target_fraction).to_integral_value(
            rounding=ROUND_CEILING
        )
    )
    return min(maximum if maximum is not None else passage_count, max(1, proportional))


_SPEND_CAP_FAILURE_PREFIX = "spend_cap_microusd="


def spend_cap_failure_detail(cap_usd: Decimal) -> str:
    cap_microusd = int(cap_usd * Decimal("1000000"))
    if cap_microusd <= 0:
        raise ValueError("spend cap must be positive")
    return f"{_SPEND_CAP_FAILURE_PREFIX}{cap_microusd}"


def spend_cap_failure_microusd(detail: str | None) -> int | None:
    if detail is None or not detail.startswith(_SPEND_CAP_FAILURE_PREFIX):
        return None
    try:
        value = int(detail.removeprefix(_SPEND_CAP_FAILURE_PREFIX))
    except ValueError:
        return None
    return value if value > 0 else None
