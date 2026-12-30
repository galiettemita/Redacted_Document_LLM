from __future__ import annotations

import re
from collections.abc import Callable
from typing import Literal

import httpx

from redacted_backend.domain.visible_examples import VisibleExample
from redacted_backend.models.openai_gateway import OpenAIHttpTransport
from redacted_backend.models.prediction_judges import JudgeLabel, judge_with_opus, judge_with_sol
from redacted_backend.models.prompts import render_prediction_judge_prompt


EvaluationOutcome = Literal["provisional", "correct", "not_correct"]
_STILL_REDACTED = re.compile(r"\[STILL\s+REDACTED\]", re.IGNORECASE)
_TARGET = "[[TARGET]]"


def validate_reference_answer(answer: str) -> str:
    answer = answer.strip()
    revealed = _STILL_REDACTED.sub(" ", answer)
    if not any(char.isalnum() for char in revealed) or len(revealed.split()) > 90:
        raise ValueError("Choose a passage with 1 to 90 revealed words")
    return answer


def judge_archive_prediction(
    *,
    example: VisibleExample,
    answer: str,
    prediction: str,
    transport: OpenAIHttpTransport,
    opus: httpx.Client | None,
    require_current: Callable[[], None],
    record_vote: Callable[[str, JudgeLabel], None],
) -> EvaluationOutcome:
    prompt = render_prediction_judge_prompt(
        around=_judge_window(example), answer=answer, prediction=prediction,
    )
    require_current()
    sol_label, sol_result = judge_with_sol(transport, prompt)
    record_vote(sol_result["model"], sol_label)
    require_current()
    if opus is None:
        return "provisional"
    opus_label, opus_result = judge_with_opus(opus, prompt)
    record_vote(opus_result["model"], opus_label)
    require_current()
    return "correct" if sol_label == opus_label == JudgeLabel.SAME else "not_correct"


def _judge_window(example: VisibleExample) -> str:
    paragraphs = example.context_window.split("\n\n")
    index = next(i for i, paragraph in enumerate(paragraphs) if _TARGET in paragraph)
    before, _, after = paragraphs[index].partition(_TARGET)
    start = max(0, index - 1) if not before.strip() else index
    end = index + 1 if after.strip() else index + 2
    return "\n\n".join(paragraphs[start:end])
