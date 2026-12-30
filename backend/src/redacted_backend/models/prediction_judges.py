from __future__ import annotations

import json
import re
from enum import StrEnum
from typing import Any
from uuid import uuid4

import httpx

from redacted_backend.models.openai_gateway import (
    ModelGatewayError,
    OpenAIHttpTransport,
    _output_text,
)
from redacted_backend.models.prompts import RenderedPrompt


class JudgeLabel(StrEnum):
    SAME = "same"
    PARTIAL = "partial"
    DIFFERENT = "different"


SOL_MODEL = "gpt-6-sol"
OPUS_MODEL = "claude-opus-5-5"
JUDGE_OUTPUT_TOKENS = 4096
_LABEL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["label"],
    "properties": {
        "label": {"type": "string", "enum": [label.value for label in JudgeLabel]},
    },
}


def judge_with_sol(
    transport: OpenAIHttpTransport, prompt: RenderedPrompt,
) -> tuple[JudgeLabel, dict[str, Any]]:
    response = transport.create_response({
        "model": SOL_MODEL,
        "reasoning": {"effort": "medium"},
        "input": [{
            "role": "user",
            "content": [{"type": "input_text", "text": prompt.text}],
        }],
        "store": False,
        "tools": [],
        "truncation": "disabled",
        "max_output_tokens": JUDGE_OUTPUT_TOKENS,
    }, client_request_id=f"paper-judge-{uuid4()}")
    body = response.body
    if body.get("status") != "completed":
        raise ModelGatewayError("judge_incomplete", f"{SOL_MODEL} did not finish")
    model = _require_model(body, SOL_MODEL, r"(?:-\d{4}-\d{2}-\d{2})?")
    return _label(_output_text(body), SOL_MODEL), {
        "model": model,
        "response_id": body.get("id"),
        "request_id": response.request_id,
        "usage": body.get("usage"),
    }


def judge_with_opus(
    client: httpx.Client, prompt: RenderedPrompt,
) -> tuple[JudgeLabel, dict[str, Any]]:
    try:
        response = client.post("/v1/messages", json={
            "model": OPUS_MODEL,
            "max_tokens": JUDGE_OUTPUT_TOKENS,
            "messages": [{"role": "user", "content": prompt.text}],
            "output_config": {
                "effort": "medium",
                "format": {"type": "json_schema", "schema": _LABEL_SCHEMA},
            },
        })
        response.raise_for_status()
        body = response.json()
    except httpx.HTTPStatusError as error:
        raise ModelGatewayError(
            "judge_provider_error", f"{OPUS_MODEL} returned HTTP {error.response.status_code}",
        ) from error
    except (httpx.RequestError, ValueError) as error:
        raise ModelGatewayError(
            "judge_provider_error", f"{OPUS_MODEL} response unavailable",
        ) from error

    if not isinstance(body, dict) or body.get("stop_reason") != "end_turn":
        raise ModelGatewayError("judge_incomplete", f"{OPUS_MODEL} did not finish")
    model = _require_model(body, OPUS_MODEL, r"(?:-\d{8})?")
    blocks = body.get("content", [])
    try:
        results = [block["text"] for block in blocks if block.get("type") == "text"]
        if len(results) != 1:
            raise ValueError("Expected one output block")
        parsed = json.loads(results[0])
        if not isinstance(parsed, dict) or set(parsed) != {"label"}:
            raise ValueError("Expected one label")
        label = JudgeLabel(parsed["label"])
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ModelGatewayError("judge_invalid_output", f"{OPUS_MODEL} returned no valid label") from error
    return label, {
        "model": model,
        "response_id": body.get("id"),
        "request_id": response.headers.get("request-id"),
        "usage": body.get("usage"),
    }


def _require_model(body: dict[str, Any], expected: str, snapshot_suffix: str) -> str:
    model = body.get("model")
    if not isinstance(model, str) or re.fullmatch(re.escape(expected) + snapshot_suffix, model) is None:
        raise ModelGatewayError("judge_model_mismatch", f"Expected {expected}")
    return model


def _label(text: str, model: str) -> JudgeLabel:
    try:
        return JudgeLabel(text.strip().lower())
    except ValueError as error:
        raise ModelGatewayError("judge_invalid_output", f"{model} returned no valid label") from error
