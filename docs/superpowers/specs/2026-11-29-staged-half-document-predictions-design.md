# Staged half-document predictions design

## Intent

Put materially more real predictions into the current production workspace before dense retrieval finishes. While `best_available_foiarchive_bm25_v1` is the strongest ready basis, one durable document action targets the first half of prepared passages in geometric document order, subject to a server-owned maximum of 18 passages and the authorized cumulative provider ceiling of $20.00. Once the certified full basis activates, the existing 100% full-document action replaces this staged rollout.

## User-visible outcome

- A staged-ready uploaded PDF offers **Predict available passages** instead of only **Predict passage**.
- One click schedules the eligible staged subset and streams genuine predictions progressively into their existing passage-linked cards.
- For documents with 36 or fewer passages, the target is `ceil(passage_count * 0.50)`.
- For larger documents, the target is capped at 18 passages so the browser cannot create an unbounded paid batch.
- Failed or cancelled staged jobs remain retryable; completed staged jobs are reused and never regenerated merely because the action is clicked again.
- When `best_available_foiarchive_v1` or `paper_exact_v1` becomes ready, the existing **Predict all passages** / **Predict remaining passages** behavior still targets every passage on that immutable full basis.

The ordinary UI does not mention BM25, dense retrieval, spend accounting, or research implementation details.

## Server-owned rollout policy

Add `REDACTED_BM25_STAGE_TARGET_FRACTION`, defaulting to `1.0` for backward-compatible deployments and configured locally to `0.50`. Keep `REDACTED_BM25_STAGE_MAX_PREDICTIONS_PER_DOCUMENT` as the absolute ceiling and configure it locally to `18`.

For a fully prepared document with `N > 0` current passages, the staged document limit is:

`min(max_predictions_per_document, max(1, ceil(N * target_fraction)))`

The backend calculates this value inside the existing document scheduling transaction. The browser cannot supply or raise either value. Selected-passage scheduling uses the same ordered eligibility and total consuming-job policy, including completed jobs, so an old browser cannot bypass the fraction or maximum by scheduling passages sequentially.

The document scheduling request may pin `best_available_foiarchive_bm25_v1` as its expected basis. If readiness changes before the transaction, the request fails before job creation or dispatch instead of silently switching to a full, model-only, or unavailable basis. Pinned staged recovery loads only current-revision jobs on that basis and rejects a queued or running job from another basis before creating work.

## Browser contract

Readiness continues to identify the strongest ready basis. The workspace treats the staged BM25 basis as eligible for a partial document action and the two full bases as eligible for the existing complete document action.

Readiness also returns the staged target fraction and absolute maximum. The browser derives the current target from the detected passage count and disables the staged bulk action once that many staged passage results exist. On refresh, basis-filtered document recovery repopulates the current staged jobs and results before the action is enabled. The copy is **Predict available passages** initially and **Predict remaining available passages** after partial completion; it does not promise a literal half when the absolute or spending ceiling is lower.

A staged scheduling response is accepted only when:

- the document identity matches;
- blockers are empty;
- at least one accepted current-revision job exists;
- every accepted job uses `best_available_foiarchive_bm25_v1`;
- accepted and deferred passage IDs are unique, disjoint, known, and together cover the prepared document;
- no accepted job is blocked, failed, cancelled, duplicated, or carries blockers.

The event stream is opened only after that validation. Progressive results, durable recovery, edit locking, and replacement locking reuse the existing full-document machinery.

Existing completed, queued, or running staged jobs count toward the proportional total even if an older client created one outside the newly ordered eligible prefix. Such current staged jobs are recovered rather than repeated, and the scheduler fills only the remaining slots with ordered eligible passages. Failed and cancelled jobs do not consume a slot; a later document run uses a new run key and may replace their eligible slots without regenerating completed work.

## Spending safety

The local effective cumulative provider ceiling becomes exactly `$20.00`. Existing settled usage remains charged against it. Historical settled usage is `$7.901545` across 12 two-call passage predictions, leaving `$12.098455`; 18 is a scheduling ceiling selected from the historical average, not a spend guarantee or a promise that every batch reaches 18. Prior maximum reservations reached roughly `$1.376` per two-call passage, so larger prompts or outputs may stop the batch earlier.

The durable microdollar ledger remains authoritative. Every query and prediction request reserves its maximum before dispatch and settles to actual usage. If prompt size or output usage would exceed the remaining ceiling, that request fails closed without provider traffic. No test, deployment, readiness check, or scheduling request itself makes a provider call.

## Scientific boundary

- Staged results remain the honest two-list full-corpus BM25 basis.
- The rollout does not claim four-list retrieval or Andrew Tang's completed method.
- Completed staged results retain their immutable basis after dense activation.
- Full-basis runs may replace staged coverage with separately scheduled four-list predictions; staged results never count as completed full-basis results.
- This feature improves passage coverage, not hidden-text accuracy, blackout-detection recall, or scientific certification.

## Failure behavior

- A readiness race or mixed-basis response creates no accepted browser run.
- An incomplete context set creates no staged bulk jobs.
- A staged-pinned run with an active job on another basis creates no staged jobs.
- Deferred passages make no retrieval or provider call.
- Budget exhaustion preserves completed cards and leaves unstarted passages retryable after an explicitly higher ceiling.
- Browser closure does not cancel durable queued jobs; reopening recovers current jobs and results.
- Dense building, finalization, certification, and activation continue independently.

## Approaches

### Selected: 50% target plus an 18-passage server ceiling

This directly increases live coverage, adapts to document size, uses the existing durable scheduler, and bounds the new paid-call surface under the authorized ceiling.

### Rejected: raise the existing absolute limit to 18 only

This is simpler but would predict all passages in small documents rather than the requested partial rollout and would not express the user's 50% target.

### Rejected: let the browser schedule passages sequentially

This would stop when the tab closes, duplicate server policy, and let browser state influence paid-call scope.

### Rejected: wait for dense retrieval

This preserves the old one-passage experience for several more days and does not meet the request for visible progress now.

## Acceptance criteria

- Staged document scheduling accepts exactly `min(18, ceil(N * 0.50))` ordered passages in the configured local deployment and defers the remainder.
- Policy boundaries are pinned for `N=1`, odd counts, `N=36`, `N=37`, invalid fractions, and the backward-compatible `1.0` default.
- Expected staged-basis pinning fails atomically if readiness changes.
- Basis-filtered recovery, an older staged completion outside the ordered prefix, and failed/cancelled slot replacement never duplicate completed provider work or exceed the proportional total.
- The workspace offers one staged bulk action, validates partial responses before streaming, and renders progressive results.
- The workspace rejects unknown, duplicated, overlapping, incomplete, mixed-basis, or zero-accepted staged responses before opening the event stream, and refresh recovery does not re-enable an exhausted staged action.
- Budget exhaustion preserves completed cards, unlocks the workspace, and permits a later retry only after the configured ceiling is raised.
- Full-basis readiness still offers 100% prediction and never counts staged cards as full completion.
- The effective runtime cap is exactly `$20.00`; tests and deployment make zero provider calls.
- Backend and frontend focused suites, full suites, typecheck, production build, Compose validation, live readiness, and the local workspace smoke check pass.
- Dense runner, finalizer, activator, and supervisor remain healthy throughout deployment.
