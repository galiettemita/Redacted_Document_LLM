# Redacted Document LLM

The repository contains two deliberately separate experiences: an always-available fictional interactive demo with simulated predictions, and a production prediction path from an uploaded PDF to passage-linked model output. The real path connects PDF upload, automatic redaction detection, stable correction, visible-date detection, document-wide context preparation, durable Dramatiq execution, GPT-6 Astra generation, resumable SSE, and real sidebar cards. It can run Andrew Tang's frozen Appendix F closed-book prompt as an honestly labelled model-only prediction, or use the pinned best-available FOIArchive snapshot through Andrew-shaped BM25/BGE four-list retrieval. The future exact-paper corpus gate remains separate and fail closed. It never fabricates an uploaded-document result.

## Backend foundation

Requirements:

- Docker Desktop with Docker Compose.
- `uv` for running Python tests directly.

Run the backend tests:

```bash
cd backend
uv run pytest
```

Validate the local service definition:

```bash
docker compose config
```

Start the stateful dependencies first:

```bash
docker compose up -d postgres redis
```

Build the API and real worker images and apply migrations before starting them. This order
ensures the retention service never runs against an older schema:

```bash
docker compose build backend worker
docker compose run --rm backend alembic upgrade head
docker compose up -d backend worker
```

Then open `http://127.0.0.1:8000/v1/readiness`. The real worker starts and publishes its Redis heartbeat even when corpus artifacts, OpenSearch, and model approval are absent. Its prediction runtimes are constructed lazily and cached separately by immutable prediction basis; there is no fallback or automatic basis change. HTTP, database, worker, corpus/retrieval, and model readiness remain separate. `prediction_bases` reports operational and approval state for each basis, `strongest_ready_basis` reports the basis a newly scheduled job would receive, and `prediction_ready` becomes true when at least one basis is both operational and separately approved. Docker's dependency-free liveness probe uses `/v1/health`, so an unavailable retrieval service cannot mark the HTTP process dead while `/v1/readiness` reports the closed gate. Docker publishes the database, Redis, and API on `127.0.0.1` only; the worker publishes no port.

Compose starts one prediction worker process with four threads. Each free thread takes the next queued passage, and the browser receives completed results individually. Provider rate limits still apply. Set `REDACTED_ANALYSIS_WORKER_THREADS=1` in the local `.env` and recreate the worker to return to serial execution. For PostgreSQL concurrency regression tests, set `REDACTED_TEST_POSTGRES_URL` to a disposable test database.

### Ground-truth comparison

Click the **Ground Truth** heading on a saved prediction to attach the later release. The app attempts to match the saved passages in the background. Click the text in a **Ground Truth** cell, verify it against the reference PDF, and press **Enter** to confirm. Use **Shift+Enter** for a line break and **Escape** to cancel. A dash means the app has no candidate text for the cell. Use `[STILL REDACTED]` for withheld portions of a partial reference. The reference file is used by the local comparison endpoint and discarded after each search. Confirmed text is kept in the current browser workspace session.

Drag the divider to give either column more room. Shared wording is light green, additional wording in the prediction is underlined in red, and omitted reference wording is light red. Highlights require confirmed reference text. A partial reference remains unmarked.

Andrew's method evaluates hidden facts with judge agreement. The app adds a word-level visual comparison, local word-anchor alignment, and reference confirmation. The comparison leaves the saved output intact and the reference PDF stays out of the model prompt and retrieval corpus. For audits, the local `/v1/analysis/{job_id}/model-input` endpoint returns the reconstructed prompt only when it matches the saved hash.

A reference suggestion now requires both a matching page position and unique adjacent wording or a nearby field label. Short numeric text on scanned pages also requires agreement between the PDF text layer and a local OCR pass on that box. Conflicts go to manual review. The detector checks reading order before it groups stacked boxes into a passage, so readable text after the first box or before the second can keep the boxes separate.

Andrew compares the two images directly in Appendix F and uses a separate image-based box check in Appendix B. This application uses text and geometry to check the location and a local cropped-image OCR check for numeric text. Those checks support the app's review flow. The paper experiment also requires its verified public archive, both lexical and dense retrieval, a closed-book control, and fact-based judge agreement. Check `paper_exact_v1` readiness before running an exact reproduction.

The production model-only path is implemented but disabled by default. It requires the database, live worker heartbeat, configured model key, master paid-call approval, and separate model-only approval; it does not require corpus manifests, OpenSearch, BM25, BGE, or FAISS. Do not enable these values until the exact one-passage request has been counted, its expected and maximum cost have been shown, and one live generation has been explicitly approved:

```dotenv
REDACTED_OPENAI_API_KEY=your-real-key
REDACTED_ALLOW_PAID_MODEL_CALLS=true
REDACTED_ALLOW_MODEL_ONLY_CALLS=true
REDACTED_ALLOW_BEST_AVAILABLE_CALLS=false
REDACTED_ALLOW_PAPER_EXACT_CALLS=false
```

Keep the real key only in the untracked root `.env` file. Compose passes these values to both the API and worker. After the paid-call gate is approved, rebuild/restart the two services with `docker compose up -d --build backend worker`, then confirm `/v1/readiness` reports `"strongest_ready_basis":"model_only_v1"` before selecting **Predict passage**. Enabling the two approval switches authorizes provider token-count and generation requests; it is not a no-spend verification step.

While the dense index is building, the production BM25 path can predict every passage with a prepared visible query. It searches the verified best-available index once with visible context and once with the model-produced query, then uses the fused evidence for the prediction. This path has a separate approval switch and starts disabled.

```dotenv
REDACTED_ALLOW_PAID_MODEL_CALLS=false
REDACTED_ALLOW_STAGED_BM25_CALLS=false
```

With both approval switches false, rebuilding the services and opening `/v1/readiness` verifies the corpus, live BM25 count, and search probe without making a provider request. Enabling this path requires both `REDACTED_ALLOW_PAID_MODEL_CALLS=true` and `REDACTED_ALLOW_STAGED_BM25_CALLS=true`. Model-only, full best-available, and exact-paper approvals remain independent. The app records each provider attempt and settles completed calls in its durable ledger. A blank `REDACTED_PROVIDER_SPEND_CAP_USD` leaves spending uncapped by the app. Setting a positive value enables an optional cumulative ceiling shared by paid prediction modes.

After complete corpus artifacts exist and the one-passage paid-call gate has been approved, start the retrieval profile:

```bash
REDACTED_CORPUS_ROOT=/absolute/path/to/corpus \
docker compose --profile retrieval up --build backend opensearch worker
```

`REDACTED_CORPUS_ROOT` is the parent artifact directory. Exact-paper artifacts retain their existing top-level paths. Best-available artifacts live under `best-available/` as `corpus-manifest.json`, `bm25-manifest.json`, `dense/manifest.json`, `dense/recall-queries.txt`, and the dense shard directories. Compose mounts the root read-only into the API and worker while OpenSearch keeps its own writable subdirectory there. The worker image installs the locked BGE/FAISS retrieval group; the web API image remains small. Each basis has independent paths, manifests, readiness, and approval. Best-available readiness verifies the frozen corpus identity, live BM25 count, all shard ranges/checksums, the 100-query certification hash, and `recall@300 >= 0.98`; it can never satisfy `paper_exact_v1`.

OpenSearch defaults to a 4 GiB JVM heap. `REDACTED_OPENSEARCH_JAVA_OPTS` is an operator-only override for a completed, search-only local index; any smaller heap must be accepted against the live document count, readiness probe, and repeated search latency before it is retained. Do not use a reduced heap while importing or merging the BM25 index.

The upload screen sends PDFs to the local backend for validation and temporary content-addressed persistence while rendering a local object URL immediately. The browser retains only the active document UUID; after a refresh or browser reopen it reattaches to the live retained record, downloads the same temporary PDF, and resumes durable analysis events without uploading or scheduling it again. An open document refreshes readiness every minute and immediately when its window regains focus, so it notices basis activation without a reload. Recovery requests the exact readiness-selected staged or full basis; a transient recovery failure is retried after the next successful readiness refresh. Replacing the document deletes the backend record and clears that browser pointer. The backend scans every page, persists detected redactions under stable passage IDs, and prepares a separate hidden-answer-free context and `context-query-v1` retrieval input for every passage in one extraction/render pass. Structural target/redaction markers and the frozen stop-word list are removed from each query; query text, SHA-256, term count, query version, and stop-word version stay bound to the exact passage revision. The browser shows only simple preparation/prediction states and final provider results, not transcript, query, evidence, or research diagnostics.

Uploaded PDFs become inaccessible at their 24-hour deadline. A background
retention sweep marks expired records with the auditable `retention_expired`
reason, removes PDF-derived date/context/retrieval/prediction payloads, and
deletes content-addressed bytes only after the final live document reference is
gone. Physical deletion is durably recorded and retried after storage failures;
the default sweep interval is five minutes. User deletion is idempotent and
records `user_deleted`. Runtime settings cannot raise the frozen
PDF size, page, decompression, render-pixel, parser-timeout, or retention ceilings.
Normal Python logs globally redact structured PDF text, prompt/evidence fields,
authorization values, and OpenAI-style secret tokens.

Users can redraw, add, or remove passages, then choose **Predict passage**, **Predict available passages**, or **Predict all passages**, depending on the strongest ready basis. A blocked run shows a concise unavailable state while the backend records the exact gates. A ready run executes outside the request, resumes from its durable basis-specific checkpoint, filters replayed events to the newly scheduled jobs, and renders provider output in the sidebar—never over the PDF. Model-only output is labelled **Model-only prediction — no archive evidence used**; best-available output is labelled **Archive-assisted prediction — available FOIArchive snapshot used**; exact-paper output is labelled **Paper-method prediction**. The worker uses an expiring Redis heartbeat and a PostgreSQL advisory lock per job. Provider results are stored on the owning job before completion; passage changes or deletion cancel active work before another external request is allowed.

## Corpus preparation

The backend includes a resumable corpus capture, fail-closed coverage gate, deterministic chunker, and BM25 retriever for the paper's public-document collection. The authenticated `HistoryLab/foiarchive` Hugging Face snapshot is retained as a checksummed audit artifact, but a full streaming audit proved it is not the complete paper corpus: it lacks the separate `cables` collection, and every parsed `source` value is an origin URL or null rather than an archive collection label required for Andrew's exclusions. It is therefore never accepted as the finished retrieval source.

The finished source must be either a frozen local capture of the public History Lab document API or an immutable official bulk export that passes the same coverage contract. The API capture stores collection labels separately from origin URLs, uses crash-safe keyset pagination, verifies exact counts before and after every collection, and checksums every collection file. Interrupted work resumes after the last committed document without duplicating evidence.

Run the read-only storage preflight before acquiring any corpus files:

```bash
cd backend
uv run corpus preflight --path /absolute/path/to/external/volume
```

The report retains the conservative 150 GiB minimum and 250 GiB recommendation, but capacity is advisory by default: an `insufficient` result still exits successfully and does not prevent source work. To make that estimate a hard gate for an unattended environment, add `--enforce-minimum`; only that explicit mode exits with status 2 below the minimum.

Run this command on the host against the exact intended storage path. A Docker Desktop container's virtual filesystem capacity is not evidence that the Mac has enough physical free space.

Run the preflight again immediately before a large capture or index build. Source JSONL, checkpoints, chunks, and indexes remain outside Git. A capture that is interrupted, encounters an actual out-of-space write, or sees the upstream count change stays visibly incomplete and cannot pass readiness; resume truncates bytes beyond the last fsynced checkpoint before continuing.

Audit the pinned official Hugging Face bundle without expanding it to a second raw file:

```bash
huggingface-cli download HistoryLab/foiarchive foiarchive-202409.json.gz \
  --repo-type dataset \
  --revision 411cf6f86b38342683e27148be167c6094d1a10c

cd backend
uv run corpus lock-snapshot \
  --repo-id HistoryLab/foiarchive \
  --revision 411cf6f86b38342683e27148be167c6094d1a10c \
  --output ~/.cache/redacted-document-llm/corpus-audit/historylab-411cf6f-snapshot-lock.json

uv run corpus audit-bulk-export \
  --source ~/.cache/huggingface/hub/datasets--HistoryLab--foiarchive/snapshots/411cf6f86b38342683e27148be167c6094d1a10c/foiarchive-202409.json.gz \
  --snapshot-lock ~/.cache/redacted-document-llm/corpus-audit/historylab-411cf6f-snapshot-lock.json \
  --catalog corpus/historylab-huggingface-2025-catalog.json \
  --exclusions corpus/exclusions/v1.yaml \
  --output ~/.cache/redacted-document-llm/corpus-audit/historylab-411cf6f-audit.json
```

The audit verifies the locked 7,976,348,471-byte SHA-256 before streaming gzip rows and writes its small report atomically outside Git. A ready source exits 0; a valid but scientifically incomplete source still writes its evidence and exits 2. The November 16, 2026 run parsed 4,889,089 rows, 60,782 fewer than the frozen card total of 4,949,871. All 4,889,089 rows had unresolved collection identity: 1,304,229 HTTP(S) origin URLs and 3,584,860 nulls, with zero blank or unknown values. Computed canonical collection counts were empty, and `cables` was absent. If a rerun fails before publication, atomic replacement intentionally preserves the preceding verified report; the command's exit status is authoritative, and each report identifies its source revision and SHA-256. The exact external requirement is recorded in [`docs/corpus/historylab-complete-export-request.md`](docs/corpus/historylab-complete-export-request.md); that request has not been sent.

### Evaluate one passage

On the site, select a saved archive prediction. Click **Ground Truth** to attach the later release, then click the reference text, verify the words that fill the selected box, and press Enter. Click **Evaluate** to see **Closed Book** and **With Archive** with their votes. Leave any unreleased portions marked `[STILL REDACTED]` and pick a passage with at most 90 revealed words.

Without `REDACTED_ANTHROPIC_API_KEY` in the backend and worker environment, the site uses GPT-6 Sol and marks its votes **Provisional**. Configure that server-side key and recreate the backend and worker to enable the two-judge run. The website keeps judge results apart from the saved prediction and uses the same archive mode as the saved prediction. It stores evaluation progress until the upload expires.

For a Terminal evaluation and a local report, upload the redacted PDF and wait for the site to prepare it. Open the later release in a PDF viewer and verify the exact words inside the selected box.

From the checkout running the local site, open Terminal and run this command.

```bash
./scripts/evaluate-passage.zsh --document Pair_2-1.pdf --passage 'Passage 7'
```

Use the uploaded filename and passage label shown on the site. The command shows the page and visible context so you can double-check the box. Paste the verified text on one line, then type `run` to authorize calls for this evaluation. The command uses the site's configured OpenAI key and prompts privately for an Anthropic API key if `ANTHROPIC_API_KEY` is absent from your environment. GPT-6 Sol and Claude Opus 5.5 must be available to those keys. The key prompt and the evaluation run in Terminal.

1. GPT-6 Astra makes one closed-book prediction from the earlier release using the frozen Appendix F prompt.
2. GPT-6 Sol and Claude Opus 5.5 independently grade that prediction using only the target's paragraph window, the verified text and the prediction. They each return `same`, `partial` or `different`. If either returns `same`, the passage is set aside before searching for evidence.
3. For passages that pass the screen, GPT-6 Astra generates a query, searches the selected archive and makes one prediction. Both judges grade it independently. The result counts as correct only when both return `same`. A failed or malformed judge response leaves the evaluation incomplete.

The default `--basis keyword` uses the live FOIArchive keyword index. Use `--basis closed-book` for the screening step alone. `--basis hybrid` requires the certified dense index and its live approval. `--basis paper` requires the complete verified paper corpus, its indexes and its live approval. The command checks the requested mode and stops if it is unavailable.

Add `--openai-only` to preview both predictions using your configured OpenAI API key. GPT-6 Sol grades each prediction, and the archive-assisted arm runs even when Sol rates the closed-book answer `same`. The terminal and report label these one-judge votes as provisional. Remove the flag to use Andrew's two-judge screen.

Private newline-delimited JSON reports go to `var/paper-evaluation/` and contain the verified text, model outputs, judge votes, provider IDs and usage, and any retrieval queries and evidence. The generator receives the earlier release and, when applicable, the archive excerpts. The verified answer goes only to the judge prompts. The command leaves site predictions and their display intact. Astra requests use the existing provider ledger. The manually started judge calls are billed by their respective providers and record usage in the evaluation report.

The one-passage run implements the paper's closed-book screen and pass@1 vote rule. For judging and the archive context query, it uses the target paragraph plus a neighboring paragraph on a side where the target reaches the paragraph boundary. The app derives those paragraph boundaries from the PDF. Manual reference confirmation, standard-tier requests, and the 4,096-token judge output cap are implementation choices. Opus receives the same Appendix F prompt as Sol with a JSON enum to constrain its vote to the paper's three labels. The keyword run uses two retrieval lists and the available corpus. It does not measure the paper's already-public classifications, oracle condition or pass@5.

### Best-available FOIArchive production path

The audited Hugging Face snapshot is now supported as an honest best-available production basis. It remains scientifically distinct from an exact reproduction; the four fixed limitations are recorded verbatim in [`4-bulletpoint-limitations.md`](4-bulletpoint-limitations.md). Every imported document uses the literal `historylab-unlabeled` corpus identity, and no missing collection label or publication date is inferred.

Keep the 7.98 GB gzip in its existing cache and link it into the ignored artifact workspace rather than copying it:

```bash
mkdir -p var/corpus/best-available
ln -s /absolute/path/to/foiarchive-202409.json.gz \
  var/corpus/best-available/foiarchive-202409.json.gz
```

The importer validates the pinned filename, byte count, SHA-256, snapshot, catalog, canonical audit, limitations hash, counts, and reason set before writing. It streams gzip rows, checkpoints fsynced output, detects duplicate document IDs on disk, and resumes without duplicating chunks:

```bash
cd backend
uv run corpus build-best-available-chunks \
  --source ../var/corpus/best-available/foiarchive-202409.json.gz \
  --snapshot-lock corpus/historylab-huggingface-2025-snapshot-lock.json \
  --catalog corpus/historylab-huggingface-2025-catalog.json \
  --audit corpus/historylab-huggingface-2025-audit.json \
  --limitations ../4-bulletpoint-limitations.md \
  --output ../var/corpus/best-available/chunks.jsonl \
  --checkpoint ../var/corpus/best-available/chunks-checkpoint.json \
  --manifest ../var/corpus/best-available/corpus-manifest.json
```

Start the pinned OpenSearch service, then build or resume the separately named BM25 index:

```bash
cd ..
REDACTED_CORPUS_ROOT=/absolute/path/to/repository/var/corpus \
  docker compose --profile retrieval up -d opensearch

cd backend
uv run corpus build-best-available-bm25 \
  --chunks ../var/corpus/best-available/chunks.jsonl \
  --corpus-manifest ../var/corpus/best-available/corpus-manifest.json \
  --output-manifest ../var/corpus/best-available/bm25-manifest.json \
  --checkpoint ../var/corpus/best-available/bm25-checkpoint.json \
  --opensearch-url http://127.0.0.1:59200
```

The compressed dense build is benchmark-first and runs locally on CPU. It does not require a cloud GPU, managed vector database, provider credential, or model call. Stored document directions use the versioned `symmetric-int8-direction-v1` representation; FAISS training, candidate insertion, recall certification, and final rescoring all dequantize and renormalize those same signed bytes to float32.

Run the fixed 100,000-row benchmark before requesting approval for a full build:

```bash
uv run corpus benchmark-best-available-dense \
  --chunks ../var/corpus/best-available/chunks.jsonl \
  --corpus-manifest ../var/corpus/best-available/corpus-manifest.json \
  --output-directory ../var/corpus/best-available/dense-benchmark
```

The benchmark reports setup, encoding, IVF-PQ training, candidate insertion, and recall-certification probe time separately. Its projection scales row-dependent work by corpus rows and fixed candidate overhead by the expected shard count. Record rows per second, peak resident memory, actual bytes per row, projected full-build time and bytes, and current free disk. Do not start the full build unless projected final artifacts are at most 16 GiB and at least 4 GiB of host disk would remain free.

Completed benchmark embeddings are checksum-bound to the corpus, offset table, dense semantics, and deterministic training selection before they can be reused. On macOS, FAISS benchmark work runs in a fresh Torch-free process so the separately bundled PyTorch and FAISS OpenMP runtimes cannot collide. The production builder uses the same boundary after resumable BGE encoding: FAISS training, candidate-shard construction, and recall certification run in the isolated process, while the parent publishes nothing until their normal checksum, recall, and storage gates pass.

For the complete local run, use the durable single-instance wrapper instead of keeping the manual command attached to a terminal:

```bash
./scripts/run-local-dense-build.zsh status
./scripts/run-local-dense-build.zsh start
./scripts/run-local-dense-build.zsh status
```

`start` launches exactly one CPU process under a macOS `launchd`-managed `caffeinate` job so it survives the calling terminal; the tested non-managed fallback uses `nohup` with `caffeinate`. The launchd job removes itself after either success or failure, preventing an operating-system restart loop. It runs the fixed 100,000-row benchmark first, chooses the smallest measured shard size that preserves the 16-GiB ceiling while targeting at least two-hour embedding checkpoints, requires at least 4 GiB projected free host storage, and only then starts or resumes the 14,549,269-row build. Its ignored state, PID, benchmark/build reports, and append-only log live in `var/corpus/best-available/dense-build-state/`. A stopped benchmark reports that a restart is required unless its complete checksum-bound sample is already recoverable; a stopped production build reuses its checksum-verified embedding checkpoints. A PID that belongs to an unrelated live process is reported and never signaled. This runner performs no provider request and changes no model-spending approval.

The repository includes a reverse-order CPU accelerator for higher-memory hosts, but do not run it on the current 32-GiB local Mac. A sustained two-model test triggered memory compression and reduced combined throughput; the single primary encoder recovered to approximately 8.5–9.1 passages per second after the accelerator stopped.

The completed 213-shard runtime needs a Docker Desktop memory limit of at least 16 GiB. A representative FAISS measurement projected the resident candidate indexes alone at about 6.38 GiB; OpenSearch, the prediction worker, and bounded exact rescoring must fit beside them. In Docker Desktop, open **Settings**, choose **Resources**, choose **Advanced**, move **Memory limit** to **16 GB**, and select **Apply & restart**. After Docker returns, verify the effective VM limit before latency certification:

```bash
docker info --format '{{.MemTotal}}'
```

The value must be at least `16000000000`. Restart the Compose services and the `retrieval`-profile OpenSearch service after a Docker Desktop restart; changing this limit does not affect the host-managed dense encoder or its published checkpoints.

Start the separate durable finalizer once while the build is running:

```bash
./scripts/finalize-local-dense-build.zsh start
./scripts/finalize-local-dense-build.zsh status
```

The finalizer sleeps while the benchmark/build is active and survives the calling terminal under its own single-instance `launchd`/`caffeinate` process. It does not invoke Docker until the build has published its recall-certified manifest. It then runs the frozen latency certification and final verification commands in the same worker image used for predictions, using a narrowly scoped read-write corpus mount only for the latency report. Its ignored PID, state, command reports, and log live under `var/corpus/best-available/dense-finalizer-state/`. A terminal benchmark, storage, or build failure blocks finalization without deleting artifacts or making a provider call.

For unattended local operation, `scripts/supervise-local-dense-pipeline.zsh run` performs one fail-closed health pass over the runner, finalizer, and activator. It restarts the runner only when status explicitly reports a stopped, resumable `building` phase, and restarts the two downstream waiters only from their stopped `not_started`, `starting`, or `waiting` phases. It never signals a live process or retries a terminal state. The local Mac installation invokes this command through `~/Library/LaunchAgents/com.redacted-document-llm.dense-supervisor.plist` at login and every five minutes, with an explicit executable search path covering the local `uv` and Docker Desktop binaries; inspect it with `launchctl print "gui/$(id -u)/com.redacted-document-llm.dense-supervisor"`.

After the measured storage gate passes, build the resumable compressed index. Each shard contains at most 1,000,000 consecutive chunks and publishes atomically. Completed `embeddings.i8` checkpoints are checksum-verified and hard-linked into final shards, so an interruption does not force re-encoding or duplicate their physical bytes. Certification combines the 50 frozen public application-shaped queries with 50 stable-hash title/opening-text queries from the verified corpus, scans the stored int8 directions exactly in bounded blocks, and refuses to publish the top manifest below `recall@300 = 0.98` or above the 16 GiB artifact ceiling:

```bash
uv run corpus build-best-available-dense \
  --chunks ../var/corpus/best-available/chunks.jsonl \
  --corpus-manifest ../var/corpus/best-available/corpus-manifest.json \
  --application-queries corpus/best_available_application_queries.txt \
  --certification-queries ../var/corpus/best-available/dense/recall-queries.txt \
  --output-directory ../var/corpus/best-available/dense \
  --output-manifest ../var/corpus/best-available/dense/manifest.json
```

After the local build publishes and verifies every shard, certify the frozen five-second warm-search ceiling in the same worker image that serves predictions. Certification deserializes the FAISS template and every candidate, requires a complete dense list for every query, and binds the report to the exact manifest and local platform. This writes only the latency report and makes no provider call:

```bash
cd /absolute/path/to/Redacted_Document_LLM
PROJECT_ROOT=$PWD
docker compose build worker
docker compose run --rm --no-deps \
  -e REDACTED_RUNTIME_ROLE=worker \
  -v "$PROJECT_ROOT/var/corpus:/artifacts/corpus:rw" \
  worker corpus certify-best-available-dense-latency \
  --chunks /artifacts/corpus/best-available/chunks.jsonl \
  --dense-directory /artifacts/corpus/best-available/dense \
  --dense-manifest /artifacts/corpus/best-available/dense/manifest.json \
  --certification-queries /artifacts/corpus/best-available/dense/recall-queries.txt \
  --output /artifacts/corpus/best-available/dense/latency-report.json

docker compose run --rm --no-deps \
  -e REDACTED_RUNTIME_ROLE=worker \
  -v "$PROJECT_ROOT/var/corpus:/artifacts/corpus:rw" \
  worker corpus verify-best-available-dense \
  --chunks /artifacts/corpus/best-available/chunks.jsonl \
  --corpus-manifest /artifacts/corpus/best-available/corpus-manifest.json \
  --dense-directory /artifacts/corpus/best-available/dense \
  --dense-manifest /artifacts/corpus/best-available/dense/manifest.json \
  --certification-queries /artifacts/corpus/best-available/dense/recall-queries.txt \
  --latency-report /artifacts/corpus/best-available/dense/latency-report.json
```

With all provider approvals still false, restart the API and worker and check `/v1/readiness`. The expected safe state is `best_available_foiarchive_v1.operational=true`, `approved=false`, and `ready=false`. Do not enable best-available generation from the artifact build alone. First count the exact own-query request and the resulting evidence-bound prediction request, show their expected and maximum combined cost, and obtain a new explicit approval for that two-stage call. Only then set the master and best-available flags; keep the other basis flags false unless separately approved:

```dotenv
REDACTED_ALLOW_PAID_MODEL_CALLS=true
REDACTED_ALLOW_MODEL_ONLY_CALLS=false
REDACTED_ALLOW_BEST_AVAILABLE_CALLS=true
REDACTED_ALLOW_PAPER_EXACT_CALLS=false
```

For an already authorized local stack, the guarded activator can be started before the dense build finishes:

```bash
scripts/activate-local-full-predictions.zsh start
scripts/activate-local-full-predictions.zsh status
```

It waits for the independent finalizer, requires the verified 14,549,269-passage report, `recall@300 >= 0.98`, and warm search at or below five seconds, then atomically enables only `REDACTED_ALLOW_BEST_AVAILABLE_CALLS`, recreates the API and worker, and records success only when `/v1/readiness` selects `best_available_foiarchive_v1`. Each readiness probe has separate connection and total-transfer deadlines bounded by the overall activation window, so a hung HTTP request cannot freeze activation indefinitely. The activator never invokes an upload, prediction, token-count, or provider endpoint. A failed finalizer, invalid report, disabled master approval, failed Compose recreation, timed-out readiness probe, or unready live service remains a visible terminal failure instead of silently falling back.

Full archive-assisted prediction cards show their concise basis label and the provider result. The staged path shows only the provider result. Corpus audit details, queries, evidence, checkpoints, implementation state, and research limitations remain in backend provenance and documentation rather than the document UI.

Freeze a downloaded copy of the Office of the Historian's official FRUS metadata:

```bash
cd backend
uv run corpus freeze-frus \
  --input /absolute/path/to/frus-metadata.xml \
  --output /absolute/path/to/frus-publication-manifest.json \
  --retrieved-at 2026-11-12T00:00:00-05:00
```

When `https://api.foiarchive.org/corpora` is healthy, start or resume the complete collection-aware capture:

```bash
cd backend
uv run corpus capture-api \
  --output-root /absolute/path/to/corpus/historylab-api
```

Andrew's removed “CIA reading-room files” bucket is mapped to History Lab's `briefing` collection: Appendix C explicitly retains CREST while removing the small 2019+ bucket, and History Lab describes `briefing` as the CIA Current/Central Intelligence Bulletin releases while its separate `cia` collection is CREST. The mapping and citations are hashed in [`backend/corpus/exclusions/v1.yaml`](backend/corpus/exclusions/v1.yaml). The policy remains unready only for full-capture FRUS verification. The coverage command requires a non-empty `cables` collection, no unknown collection or FRUS identifiers, exactly the ten 2019-2024 FRUS volumes reported by Appendix C, and a total within the rounding interval implied by the paper's 5.55M-file report. A different count is reported as a source-version gap, not silently accepted.

After the capture and exclusion manifest are complete, create the coverage report and deterministic chunks:

```bash
cd backend
uv run corpus validate-capture \
  --capture-root /absolute/path/to/corpus/historylab-api \
  --capture-manifest /absolute/path/to/corpus/historylab-api/capture-manifest.json \
  --exclusions corpus/exclusions/v1.yaml \
  --frus-manifest /absolute/path/to/frus-publication-manifest.json \
  --output /absolute/path/to/corpus/coverage-report.json

uv run corpus build-chunks \
  --capture-root /absolute/path/to/corpus/historylab-api \
  --capture-manifest /absolute/path/to/corpus/historylab-api/capture-manifest.json \
  --coverage-report /absolute/path/to/corpus/coverage-report.json \
  --exclusions corpus/exclusions/v1.yaml \
  --output /absolute/path/to/corpus/chunks.jsonl \
  --manifest /absolute/path/to/corpus/manifest.json
```

Only after that coverage report is ready may the pinned OpenSearch 3.9.0 profile be started and the real index built:

```bash
REDACTED_CORPUS_ROOT=/absolute/path/to/corpus docker compose --profile retrieval up -d opensearch
cd backend
uv run corpus build-bm25 \
  --chunks /absolute/path/to/corpus/chunks.jsonl \
  --corpus-manifest /absolute/path/to/corpus/manifest.json \
  --output-manifest /absolute/path/to/corpus/bm25-manifest.json
```

Create a newline-delimited recall sample from real visible-only queries, then build the pinned dense index:

```bash
uv run corpus build-dense \
  --chunks /absolute/path/to/corpus/chunks.jsonl \
  --corpus-manifest /absolute/path/to/corpus/manifest.json \
  --recall-queries /absolute/path/to/corpus/visible-recall-queries.txt \
  --output-directory /absolute/path/to/corpus/dense \
  --output-manifest /absolute/path/to/corpus/dense-manifest.json
```

The sparse index uses the standard Unicode tokenizer, a versioned lowercase stop-word list, no stemming, and frozen BM25 parameters `k1=1.2` and `b=0.75`. The dense index uses the immutable `BAAI/bge-base-en-v1.5` revision recorded in the scientific manifest, normalized 768-dimensional embeddings, float16 exact re-scoring, and FAISS HNSW candidates with `M=32`, `efConstruction=200`, and `efSearch=512`. Both searches are capped at the paper's exact top 300 and record query, corpus, and index provenance. Dense build and readiness fail unless measured `recall@300` is at least `0.98`. Do not treat the service as corpus-ready unless `/v1/readiness` verifies matching corpus, BM25, and dense manifests.

The BGE/FAISS/Torch packages are isolated in the locked `retrieval` dependency group. Normal development installs them through the `dev` group, while the loopback web API image deliberately excludes them and `Dockerfile.worker` installs them explicitly. This keeps the upload/API service small without replacing the real embedding implementation.

The prediction input path has the paper's four-list shape: visible context and model-produced own query are each sent independently to BM25 and dense retrieval; self-document candidates are removed before document-level reciprocal-rank fusion; and the top 100 documents retain at most two chunk-level RRF excerpts. The worker persists all four raw ranked lists, provenance, and fused evidence transactionally on the job without comparing BM25 scores to cosine scores. The browser exposes only the final passage-linked prediction, not the query or evidence text.

The Appendix F own-query, retrieval-assisted prediction, and closed-book prediction templates are frozen files. The model gateway is implemented against OpenAI's Responses API but is not called automatically: it fixes `gpt-6-astra`, medium reasoning, one user message, no system message or tools, `store: false`, disabled truncation, and a 4,096-token output reservation. It first uses the provider's exact [input-token count endpoint](https://developers.openai.com/api/docs/guides/token-counting), rejects an oversized request without silently removing evidence, and records provider IDs, usage, prompt/request hashes, immutable basis, and a versioned price estimate. The gateway follows the [Responses create contract](https://developers.openai.com/api/reference/resources/responses/methods/create) and the frozen [GPT-6 Astra limits and pricing](https://developers.openai.com/api/docs/models/gpt-6-astra). Exactly one separately approved model-only generation has been completed and recorded at $0.00591 actual cost; all paid-call approvals were closed again afterward. No retrieval-assisted provider call has been made.

## Run locally

1. Install Node.js 24 or a current compatible Node.js release.
2. In this repository, run `npm install`.
3. Start the backend and migrations as described above.
4. Run `npm run dev`.
5. Open `http://127.0.0.1:5173`.

Vite binds to loopback and proxies only `/v1` to the loopback backend. This local development setup is not a deployed or internet-facing service.

To create a production bundle, run `npm run build`. The output is written to `dist/`.

## Product flow

1. Choose **View fictional demo** from either the upload screen or an open real document. The demo is explicitly labeled **Fictional interactive demo**, and every invented result is labeled **Simulated prediction**.
2. Close the demo with its return button or Escape. Any uploaded document remains mounted and unchanged underneath; opening the demo never invokes replacement or deletion.
3. For the real path, upload a PDF. The backend scans every page, highlights stable detected passages, and prepares each one automatically while the sidebar shows only concise product states.
4. Review the highlights. Use **Correct selected area** to redraw one, **Add missed passage** for an omission, or **Remove selected passage** to confirm a false-positive removal.
5. Choose the available **Predict** action. The BM25 path schedules all passages with prepared queries and recovers saved results. The full best-available path uses both keyword and dense retrieval after its readiness checks pass. A ready model-only result is labelled **Model-only prediction — no archive evidence used**.

## Important limitations

- Visible-only context preparation runs automatically for detected passages. The date reader prefers a clear first-page header date and then looks for a stand-alone date, month/year, or year elsewhere on page one. A dated header or explicitly labeled date on a later page can also supply the date. Conflicting candidates at the same priority remain ambiguous. Any date evidence must come from reliable visible text outside redaction masks. When only a month or year is visible, model prompts show only that precision. For raster scans with very sparse embedded text, the extractor can use OCR to read the visible page instead.
- The production worker is independently live in the default stack. Model-only readiness does not require corpus indexes, but it still requires the worker heartbeat, a model key, master paid-call approval, and separate model-only approval. The November 20, 2026 no-spend loopback completed upload → detection → visible context → queued `model_only_v1` job → SSE using an injected fake transport, with zero query or retrieval calls. The November 21 no-spend archive-assisted loopback completed upload → detection → visible context → `best_available_foiarchive_v1` own-query generation → four independent ranked lists → fused evidence → basis-bound prediction → SSE, using only injected fake transports. The November 22 staged loopback completed a normal upload → two detected/prepared passages → first-passage schedule → fake provider query → two real BM25 searches → fused evidence → fake provider prediction → durable budget settlement → SSE, while durably blocking the second passage and making no network provider call. Exact-paper readiness still requires the future complete verified corpus indexes and its own approval; best-available cannot satisfy that gate.
- History Lab's replacement public MCP was healthy on November 15, 2026 and reports the expected multi-million-document collections, but its capped hosted search tools are not a bulk export and cannot replace Andrew's locally reproduced BM25/BGE indexes. The older document API still returns HTTP 502. The November 16 full audit of the immutable Hugging Face gzip verified its size and SHA-256, then found 4,889,089 unresolved rows, no canonical collection counts, and no `cables`; it remains scientifically incomplete. Full source acquisition still needs a complete enumerable export path.
- Appendix F prints `{hint}` but does not publish its substitution code or a generation token cap. The implementation records the evidence-supported rendering `It is {bucket} long.` (matching the paper's examples) and a 4,096-token provider reservation as versioned engineering choices rather than attributing either to Andrew's method.
- Stored documents become unavailable after at most 24 hours; the production retention scheduler and replacement flow retry unreferenced-byte cleanup and remove derived sensitive artifacts while retaining an auditable tombstone.
- The fictional demo is a dedicated presentation layer. Only `FictionalDemoWorkspace` imports its invented document and deterministic mock service; the real `DocumentWorkspace` remains connected exclusively to the backend HTTP/SSE prediction service.

## Project structure

- `src/features/upload/` — file validation and upload interaction.
- `src/features/viewer/` — PDF rendering, controls, overlays, and rectangle drawing.
- `src/features/predictions/` — selected passage area and ordered prediction cards.
- `src/features/demo/` — isolated fictional demo workspace.
- `src/features/workspace/` — integrated document state and responsive navigation.
- `src/services/` — typed backend transport, the real HTTP/SSE prediction adapter, and the demo-only mock adapter.
- `src/test/` — deterministic fixtures imported only by automated tests.
- `backend/src/redacted_backend/jobs/retention.py` — scheduled expiry, sensitive-artifact cleanup, and reference-safe storage deletion.
- `backend/src/redacted_backend/observability.py` — process-wide structured log redaction.

## Verification

Run:

```bash
npm test -- --run
npm run typecheck
npm run build
```

Root test discovery excludes `.worktrees/`, so stale or intentionally isolated Git worktrees cannot duplicate or destabilize the authoritative frontend suite.

The automated suite covers upload errors, object-URL cleanup, exact prediction-basis labels, normalized drawing, grouped multi-line passage selection, deterministic visible-date evidence and conflicts, revision-bound context/query/job persistence and invalidation, ordered/resumable analysis events, durable provider-attempt claims that prevent uncertain generations from being resent, structural-marker removal, safe retry/backfill/conflict behavior, PDF safety ceilings, log redaction, reference-safe retention, safe response fields, no prediction text over uploaded PDFs, sidebar ordering, replacement reset, responsive prediction-to-document navigation, the fake-transport model-only loopback with zero retrieval, the fake-transport archive-assisted loopback with two provider stages and all four retrieval lists, and the two-list loopback that schedules both prepared passages and records usage without a configured cap.
