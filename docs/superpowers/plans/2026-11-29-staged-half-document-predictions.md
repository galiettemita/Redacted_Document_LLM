# Staged Half-Document Predictions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the staged live website durably predict a server-owned 50% subset of prepared passages, capped at 18 passages and the authorized cumulative $20 provider ceiling, while preserving 100% full-basis behavior.

**Architecture:** Add one deterministic staged-limit helper and expose its fraction/maximum through readiness. Pin staged bulk requests to the staged basis, recover only matching jobs, enforce the same total policy on stale selected-passage requests, and reuse the existing document queue/SSE flow with a partial-response validator in React.

**Tech Stack:** Python 3.12, FastAPI, Pydantic 2, SQLAlchemy 2, PostgreSQL/SQLite tests, React 19, TypeScript, Vitest, Docker Compose.

**Spec:** `docs/superpowers/specs/2026-11-29-staged-half-document-predictions-design.md`

## Global Constraints

- The configured local staged target is exactly `0.50`; the absolute per-document ceiling is exactly `18`.
- The effective cumulative provider ceiling is exactly `$20.00`; the browser cannot change it.
- Tests, builds, readiness probes, and deployment make zero provider calls.
- Full bases keep strict all-passage scheduling and never count staged results as full completion.
- Dense runner, finalizer, activator, and supervisor must not be restarted or starved.
- Staged UI copy does not expose retrieval, spending, or implementation details.

## Review Focus

- A stale selected-passage client must not exceed the proportional completed/active total or schedule outside ordered eligibility; Task 2 tests both.
- A staged-pinned bulk request must create zero jobs and zero dispatches after readiness changes or while another basis is active; Task 2 tests both.
- Current staged completions outside the new ordered prefix, plus failed/cancelled jobs, must not duplicate completed work or consume the wrong number of slots; Task 2 tests these combinations.
- The browser must reject zero-accepted, incomplete, overlapping, duplicated, unknown, or mixed-basis partial responses before SSE; Task 3 tests each class.
- Refresh recovery and budget-exhausted terminal streams must not re-enable an ineffective action, hide completed cards, or leave workspace controls locked; Task 3 tests recovery and terminal behavior.

---

### Task 1: Staged rollout policy and readiness contract

**Files:**
- Modify: `backend/src/redacted_backend/config.py`
- Modify: `backend/src/redacted_backend/domain/analysis.py`
- Modify: `backend/src/redacted_backend/domain/readiness.py`
- Modify: `backend/src/redacted_backend/api/readiness.py`
- Test: `backend/tests/test_readiness.py`
- Test: `backend/tests/api/test_analysis.py`

**Interfaces:**
- Produces: `staged_document_prediction_limit(passage_count: int, target_fraction: Decimal, maximum: int) -> int`.
- Produces: `Settings.bm25_stage_target_fraction: Decimal` with `0 < value <= 1`, default `1.0`.
- Produces: `ReadinessResponse.staged_document_prediction_policy` containing `target_fraction` and `max_predictions_per_document`.

- [x] **Step 1: Write failing boundary and readiness tests**

Add literal assertions for `N=1`, `N=3 -> 2`, `N=36 -> 18`, `N=37 -> 18`, maximum `1` with default fraction `1.0`, settings rejection of `0` and values above `1`, and readiness JSON exposing the configured policy.

- [x] **Step 2: Run the focused tests and verify RED**

Run: `cd backend && uv run pytest -q tests/test_readiness.py tests/api/test_analysis.py -k 'staged_document_prediction_limit or staged_document_prediction_policy'`

Expected: FAIL because the setting, helper, and response field do not exist.

- [x] **Step 3: Implement the policy and response models**

Use `Decimal` plus ceiling arithmetic without binary-float rounding. Keep the readiness policy informational; server scheduling remains authoritative.

- [x] **Step 4: Run the focused tests and verify GREEN**

Run the Step 2 command; expect PASS.

- [x] **Step 5: Commit**

```bash
git add backend/src/redacted_backend/config.py backend/src/redacted_backend/domain/analysis.py backend/src/redacted_backend/domain/readiness.py backend/src/redacted_backend/api/readiness.py backend/tests/test_readiness.py backend/tests/api/test_analysis.py
git commit -m "feat: define staged document rollout policy"
git push origin main
```

### Task 2: Basis-pinned durable staged document scheduling

**Files:**
- Modify: `backend/src/redacted_backend/api/analysis.py`
- Modify: `backend/src/redacted_backend/db/repositories/analysis.py`
- Test: `backend/tests/api/test_analysis.py`
- Test: `backend/tests/integration/test_staged_bm25_loopback.py`

**Interfaces:**
- Consumes: `staged_document_prediction_limit(...)` from Task 1.
- Produces: document scheduling with `expected_prediction_basis=best_available_foiarchive_bm25_v1`, basis-filtered recovery, incompatible-active rejection, and partial accepted/deferred results.
- Produces: selected staged scheduling governed by the same ordered eligibility and queued/running/complete total.

- [x] **Step 1: Write failing scheduler tests**

Cover a three-passage `0.50` run accepting the first two; a 37-passage run capped at 18; zero jobs/dispatches after a readiness shift; incompatible active full job; basis-filtered recovery; a completed staged job outside the prefix; failed/cancelled slot replacement; exact-key replay; and stale selected requests that attempt to exceed or bypass the policy.

- [x] **Step 2: Run the focused tests and verify RED**

Run: `cd backend && uv run pytest -q tests/api/test_analysis.py tests/integration/test_staged_bm25_loopback.py`

Expected: new tests FAIL because staged expected-basis pinning and proportional enforcement are absent.

- [x] **Step 3: Implement minimal scheduling changes**

Allow the staged basis in `ScheduleDocumentAnalysisRequest`, calculate the effective limit once under the document lock, filter recovered jobs by basis, reject active jobs outside the expected basis, preserve strict full-basis atomicity, and reuse one repository blocker for selected and document staged requests.

- [x] **Step 4: Run the focused tests and verify GREEN**

Run the Step 2 command; expect PASS and zero provider traffic.

- [x] **Step 5: Commit**

```bash
git add backend/src/redacted_backend/api/analysis.py backend/src/redacted_backend/db/repositories/analysis.py backend/tests/api/test_analysis.py backend/tests/integration/test_staged_bm25_loopback.py
git commit -m "feat: schedule staged document prediction batches"
git push origin main
```

### Task 3: Staged bulk workspace action and response validation

**Files:**
- Modify: `src/services/backendApi.ts`
- Modify: `src/services/backendApi.test.ts`
- Modify: `src/features/workspace/DocumentWorkspace.tsx`
- Modify: `src/features/workspace/DocumentWorkspace.test.tsx`

**Interfaces:**
- Consumes: readiness staged policy and staged expected-basis document scheduling from Tasks 1–2.
- Produces: `readyDocumentPredictionBasis(...)`, staged target derivation, partial staged response validation, and **Predict available passages** / **Predict remaining available passages** behavior.

- [x] **Step 1: Write failing client and workspace tests**

Prove the client sends the staged expected basis; staged readiness shows the bulk action; one click streams multiple staged results; completed staged coverage disables the exhausted action after refresh; partial completion shows remaining copy; full readiness still shows strict all/remaining copy; and every malformed partial-response class in Review Focus opens no SSE stream.

- [x] **Step 2: Run frontend tests and verify RED**

Run: `npm test -- --run src/services/backendApi.test.ts src/features/workspace/DocumentWorkspace.test.tsx`

Expected: new tests FAIL because staged readiness remains selected-passage-only.

- [x] **Step 3: Implement the minimal staged document UI path**

Keep full validation strict with no deferred IDs. Add a staged validator that requires accepted/deferred to form one complete disjoint partition and binds every accepted job to the current revision and staged basis. Derive the target from readiness policy and current detected passage count; do not duplicate server eligibility logic.

- [x] **Step 4: Run frontend tests and verify GREEN**

Run the Step 2 command; expect PASS with no warnings.

- [x] **Step 5: Commit**

```bash
git add src/services/backendApi.ts src/services/backendApi.test.ts src/features/workspace/DocumentWorkspace.tsx src/features/workspace/DocumentWorkspace.test.tsx
git commit -m "feat: predict available staged passages"
git push origin main
```

### Task 4: Runtime configuration, documentation, deployment, and full verification

**Files:**
- Modify: `compose.yaml`
- Modify: `.env.example`
- Modify: `README.md`
- Modify: `CHECKLIST.md`
- Modify locally only: `.env`

**Interfaces:**
- Consumes: completed Tasks 1–3.
- Produces: local `target_fraction=0.50`, maximum `18`, effective provider cap `$20.00`, rebuilt backend/worker, restarted frontend, and verified live staged readiness.

- [ ] **Step 1: Add committed configuration defaults and documentation**

Pass `REDACTED_BM25_STAGE_TARGET_FRACTION` to backend and worker, document the default `1.0`, and describe the configured 50%/18 rollout and immutable $20 ledger ceiling without promising 18 completed predictions.

- [ ] **Step 2: Run complete verification before deployment**

Run: `cd backend && uv run pytest -q`; `npm test -- --run`; `npm run typecheck`; `npm run build`; `docker compose config --quiet`; `git diff --check`.

Expected: backend and frontend suites, typecheck, build, Compose validation, and diff check all pass.

- [ ] **Step 3: Configure the authorized local runtime without exposing secrets**

Set only these untracked values: `REDACTED_STAGED_BM25_SPEND_CAP_USD=20.00`, `REDACTED_BM25_STAGE_TARGET_FRACTION=0.50`, and `REDACTED_BM25_STAGE_MAX_PREDICTIONS_PER_DOCUMENT=18`. Preserve the real key and all unrelated settings.

- [ ] **Step 4: Rebuild/recreate backend and worker and restart the existing frontend service**

Run the repository's current Compose and launchd workflow. Do not upload a document or call any scheduling/provider endpoint during deployment.

- [ ] **Step 5: Verify the live no-spend deployment**

Assert API/worker/OpenSearch health, staged strongest basis, readiness policy `0.50/18`, effective cap configuration without printing the key, frontend HTTP availability, unchanged spend ledger, live dense runner/finalizer/activator PIDs, and a no-op successful supervisor pass.

- [ ] **Step 6: Update checklist, commit, and push**

```bash
git add compose.yaml .env.example README.md CHECKLIST.md docs/superpowers/specs/2026-11-29-staged-half-document-predictions-design.md docs/superpowers/plans/2026-11-29-staged-half-document-predictions.md
git commit -m "docs: ship staged half-document rollout"
git push origin main
```

- [ ] **Step 7: Continue dense checkpoint monitoring**

Verify the latest published embedding checksum and contiguous chain, then roll the publication monitor forward without restarting the encoder.
