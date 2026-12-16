# Prediction Display and Processing Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Surgically fix the four high- and six medium-severity prediction display/processing defects recorded by audit commit `c220789` without changing unrelated website behavior.

**Architecture:** Keep the existing React sidebar, prediction hook, SSE service, backend orchestrator, and OpenAI gateway boundaries. Add narrow validation and state rules at the boundary that owns each defect: UI composition in `PredictionSidebar`, transport/event handling in `httpPredictionService`, provider validation in `OpenAIGateway`, and passage attribution in `AnalysisOrchestrator`. Do not add a database migration, change public API shapes, refactor the workspace, or address the two accessibility xfails in this increment.

**Tech Stack:** React 19, TypeScript 7, Vitest 5, Python 3.12, Pydantic 2, Pytest, FastAPI SSE.

**Spec:** The strict expected-failure tests in `src/features/predictions/PredictionDisplayAudit.test.tsx`, `src/services/httpPredictionService.audit.test.ts`, `backend/tests/jobs/test_orchestrator.py`, and `backend/tests/models/test_openai_gateway.py`, introduced by audit commit `c220789`.

## Global Constraints

- Fix only the high- and medium-severity audit findings; leave the progressive-status and mobile-count accessibility xfails unchanged.
- Preserve all existing prediction provenance labels, staged-prediction disclosure rules, card order, selected-passage behavior, and uploaded-document controls.
- Preserve the current SSE URL and backend JSON/event contracts; no migration or endpoint change.
- Every fixed audit case becomes an ordinary regression test. No high/medium `it.fails` or `xfail` marker may remain.
- Fail closed on attribution or provider-contract mismatches; never display a result under a guessed passage or model.
- Keep valid single-model UI output text-identical to the current website.
- Commit each independently verified subsystem group before moving to the next.

## Review Focus

- A valid current SSE stream must still render progressively after historical events are skipped.
- Malformed events for the current job must still fail closed; only parseable events proven to belong to another job may be ignored.
- Abort behavior and fail-fast handling for permanent HTTP 4xx responses must remain unchanged while transient statuses retry.
- A normal one-model document must still show exactly one unchanged model label; only mixed-model documents gain additional labels.
- Provider model validation must use the Responses API's returned `model` field and must not silently relabel an unexpected provider response. The official response schema includes this field: https://developers.openai.com/api/reference/resources/responses/methods/create

---

### Task 1: Sidebar state and mixed-model attribution

**Files:**
- Modify: `src/features/predictions/PredictionSidebar.tsx`
- Modify: `src/features/predictions/PredictionDisplayAudit.test.tsx`
- Test: `src/features/predictions/PredictionSidebar.test.tsx`

**Interfaces:**
- Consumes: `displayPredictions: Prediction[]`, `phase: PredictionPhase`, and `error: string | null` already owned by `PredictionSidebar`.
- Produces: a unique ordered model-name list and a mutually exclusive error/empty presentation; no prop changes.

- [ ] **Step 1: Convert only the two high/medium sidebar audit cases to ordinary tests**

Remove `fails` from “keeps every result attributable when one document contains multiple models” and “does not announce an empty result when an error explains the outcome.” Leave the accessibility status test as `it.fails`.

- [ ] **Step 2: Run the sidebar audit test and verify both converted tests fail**

Run: `npx vitest run src/features/predictions/PredictionDisplayAudit.test.tsx`

Expected: two ordinary failures; the accessibility case remains one expected failure.

- [ ] **Step 3: Render all unique model names without changing the one-model case**

In `PredictionSidebar`, replace the first-model lookup with an insertion-ordered unique list from model-provenance display predictions. Render each model in its own child span inside the existing `.prediction-model-name` element, separated by text punctuation only when more than one exists.

- [ ] **Step 4: Make error and empty states mutually exclusive**

Render “No model predictions are available for this document.” only when `phase === 'empty'`, there are zero display predictions, and `error === null`.

- [ ] **Step 5: Run focused sidebar tests**

Run: `npx vitest run src/features/predictions/PredictionDisplayAudit.test.tsx src/features/predictions/PredictionSidebar.test.tsx`

Expected: all ordinary tests pass; exactly one accessibility audit test remains expected-fail.

- [ ] **Step 6: Commit the isolated UI change**

```bash
git add src/features/predictions/PredictionSidebar.tsx src/features/predictions/PredictionDisplayAudit.test.tsx
git commit -m "fix: clarify prediction sidebar states"
```

---

### Task 2: SSE event ownership and cancellation handling

**Files:**
- Modify: `src/services/httpPredictionService.ts`
- Modify: `src/services/httpPredictionService.audit.test.ts`
- Test: `src/services/httpPredictionService.test.ts`

**Interfaces:**
- Consumes: SSE frame `data`, `options.jobBases`, and existing `PredictionEventError` behavior.
- Produces: parsed current-run prediction/error/status events; unrelated parseable historical events are ignored before their event-specific schema is validated.

- [ ] **Step 1: Convert the historical-event and cancellation audit cases to ordinary tests**

Remove `fails` only from “ignores a malformed historical prediction before processing the current run” and “treats a terminal cancellation as a failed run instead of an empty result.”

- [ ] **Step 2: Run those audit tests and verify both fail for their recorded reasons**

Run: `npx vitest run src/services/httpPredictionService.audit.test.ts -t 'historical|cancellation'`

Expected: the historical event raises `invalid prediction event`; cancellation resolves instead of rejecting.

- [ ] **Step 3: Split JSON envelope parsing from event-specific validation**

Add internal functions that parse one JSON object, validate only a non-empty `job_id`, check `belongsToRun`, and then validate the full prediction/error/status payload. Invalid JSON or invalid current-job payloads remain fatal. A parseable unrelated job is ignored before missing legacy fields can fail the current run.

- [ ] **Step 4: Interpret terminal status events for current jobs**

Parse `passage.status`. Preserve queued/running/complete as informational. Convert blocked/failed/cancelled statuses with non-empty `error_code` and `error_detail` into the same deduplicated failure collection used by `passage.error`, so cancellation cannot resolve as an empty stream. Duplicate error/status pairs for the same job and code must produce one failure message.

- [ ] **Step 5: Run focused event tests**

Run: `npx vitest run src/services/httpPredictionService.audit.test.ts src/services/httpPredictionService.test.ts`

Expected: the two converted tests pass; the three remaining transport/parser audit cases are still expected-fail; all existing service tests pass.

- [ ] **Step 6: Commit event-routing changes**

```bash
git add src/services/httpPredictionService.ts src/services/httpPredictionService.audit.test.ts
git commit -m "fix: isolate current prediction stream events"
```

---

### Task 3: SSE response validation, retry classification, and visible error validation

**Files:**
- Modify: `src/services/httpPredictionService.ts`
- Modify: `src/services/httpPredictionService.audit.test.ts`
- Modify: `src/services/httpPredictionService.test.ts`

**Interfaces:**
- Consumes: HTTP `Response.status`, `Content-Type`, SSE error payload strings, existing three-reconnect ceiling, and abort signal.
- Produces: fail-fast permanent response errors, bounded retries for transient response statuses, strict SSE media validation, and non-blank displayed errors.

- [ ] **Step 1: Convert the remaining three stream audit cases to ordinary tests**

Remove `fails` from the HTML response, transient 503, and whitespace-only error tests.

- [ ] **Step 2: Run the audit file and verify those three tests fail**

Run: `npx vitest run src/services/httpPredictionService.audit.test.ts`

Expected: HTML resolves empty, 503 fails before retry, and whitespace detail is accepted.

- [ ] **Step 3: Require an SSE response media type**

After `response.ok` and before reading the body, require a `Content-Type` whose media type is `text/event-stream` case-insensitively. Throw `PredictionEventError` for a missing or different media type. Add a small `sseResponse` test helper and update existing response fixtures to send the real backend media type.

- [ ] **Step 4: Retry only transient HTTP statuses under the existing ceiling**

Classify 408, 425, 429, and 5xx responses as retryable transport failures. Reuse the current delay, abort handling, and maximum of three reconnects. Keep other 4xx responses and malformed SSE/event errors fail-fast.

- [ ] **Step 5: Reject invisible error identifiers and details**

Require trimmed non-empty `job_id`, `code`, and `detail` in error and terminal-status payloads. Preserve the backend's meaningful detail text after trimming outer whitespace.

- [ ] **Step 6: Add boundary regression cases for permanent 4xx, abort during retry, duplicate terminal errors, and valid content-type parameters**

Extend `httpPredictionService.test.ts` with literal fixtures proving: 404 performs one fetch; abort stops a retry delay; an error plus matching failed status produces one message; and `text/event-stream; charset=utf-8` is accepted.

- [ ] **Step 7: Run all stream tests and typecheck**

Run: `npx vitest run src/services/httpPredictionService.audit.test.ts src/services/httpPredictionService.test.ts src/hooks/usePredictionStream.test.tsx && npm run typecheck`

Expected: all stream high/medium tests pass with no expected failures in the audit file.

- [ ] **Step 8: Commit the transport boundary change**

```bash
git add src/services/httpPredictionService.ts src/services/httpPredictionService.audit.test.ts src/services/httpPredictionService.test.ts
git commit -m "fix: harden prediction event transport"
```

---

### Task 4: Backend passage and provider provenance validation

**Files:**
- Modify: `backend/src/redacted_backend/jobs/orchestrator.py`
- Modify: `backend/src/redacted_backend/models/openai_gateway.py`
- Modify: `backend/tests/jobs/test_orchestrator.py`
- Modify: `backend/tests/models/test_openai_gateway.py`

**Interfaces:**
- Consumes: `PredictionRecord.passage_id`, the current `VisibleExample.passage_id`, the requested model in the provider request, and the Responses API response `model` and output content.
- Produces: fail-closed processor errors before prediction persistence whenever passage attribution, returned model, or output-text type is invalid.

- [ ] **Step 1: Convert the three backend xfails to ordinary tests**

Remove the `pytest.mark.xfail` decorators from wrong-passage, non-string-output, and unexpected-model tests.

- [ ] **Step 2: Run the three tests and verify their recorded failures**

Run: `uv run pytest -q tests/jobs/test_orchestrator.py::test_orchestrator_rejects_a_prediction_for_a_different_passage tests/models/test_openai_gateway.py::test_gateway_rejects_non_string_prediction_output tests/models/test_openai_gateway.py::test_gateway_rejects_a_response_from_an_unexpected_model`

Expected: all three fail because no exception is raised.

- [ ] **Step 3: Validate passage identity before both persistence paths**

In `AnalysisOrchestrator`, add one internal validation helper used by retrieval-assisted and model-only paths, including resumed stored predictions. Require `prediction.passage_id == example.passage_id` before calling `AnalysisJobRepository.complete`; raise a processor error without appending a prediction event on mismatch.

- [ ] **Step 4: Validate provider output text types**

In `_output_text`, accept only string `text` values for `output_text` content. Raise `ModelGatewayError('output_invalid', ...)` instead of coercing dictionaries, numbers, or arrays with `str()`.

- [ ] **Step 5: Validate the returned provider model**

Before accepting a completed response, require a non-empty response `model` equal to the request's model. Raise `ModelGatewayError('provider_model_mismatch', ...)` otherwise. Update the shared valid provider response fixtures to include `model: 'gpt-6-astra'`; do not change the model displayed by the frontend.

- [ ] **Step 6: Add defense cases for resumed wrong-passage payloads and missing provider model**

Extend backend tests so both newly generated and stored predictions enforce passage identity, and both missing and mismatched provider models fail before persistence.

- [ ] **Step 7: Run focused backend tests**

Run: `uv run pytest -q tests/jobs/test_orchestrator.py tests/models/test_openai_gateway.py`

Expected: all tests pass with no xfails in these files.

- [ ] **Step 8: Commit backend validation changes**

```bash
git add backend/src/redacted_backend/jobs/orchestrator.py backend/src/redacted_backend/models/openai_gateway.py backend/tests/jobs/test_orchestrator.py backend/tests/models/test_openai_gateway.py
git commit -m "fix: validate prediction processor provenance"
```

---

### Task 5: Full regression, coverage, live smoke test, and checklist closure

**Files:**
- Modify: `CHECKLIST.md`
- Verify only: all production and test files touched above

**Interfaces:**
- Consumes: all four independently green task groups.
- Produces: a pushed main branch with no high/medium expected failures and explicit evidence that current website behavior remains covered.

- [ ] **Step 1: Confirm expected-failure inventory**

Run: `rg -n "it\.fails|pytest\.mark\.xfail" src backend/tests`

Expected: only the two out-of-scope accessibility findings remain (`PredictionDisplayAudit` progressive status and `FictionalDemoWorkspace` mobile count). No backend xfails remain from this audit.

- [ ] **Step 2: Run complete frontend verification**

Run: `npm run test:coverage && npm run typecheck && npm run build`

Expected: all ordinary frontend tests pass, exactly two accessibility expected failures remain, all configured coverage thresholds pass, typecheck exits zero, and Vite produces the production bundle.

- [ ] **Step 3: Run complete backend verification**

Run from `backend/`: `uv run pytest -q`

Expected: all ordinary backend tests pass; only environment-dependent skips remain.

- [ ] **Step 4: Smoke-test the existing local website**

Run: `curl --fail --silent --show-error --head http://127.0.0.1:5173/`

Expected: `HTTP/1.1 200 OK` without restarting or changing unrelated services.

- [ ] **Step 5: Review the final diff for scope and accidental files**

Run: `git diff --check && git status --short && git diff --stat`

Expected: no whitespace errors; no user-owned PDF, `.DS_Store`, `tmp/`, corpus, Docker state, or unrelated source is staged.

- [ ] **Step 6: Update the project checklist**

Mark the high/medium remediation complete while leaving accessibility and lower-priority audit work open.

- [ ] **Step 7: Commit and push verification/checklist closure**

```bash
git add CHECKLIST.md
git commit -m "docs: close prediction processing hardening"
git push origin main
```
