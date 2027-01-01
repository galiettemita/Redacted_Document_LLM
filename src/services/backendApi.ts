import type { PassageRect, PredictionBasis } from '../types'

export interface ComponentReadiness {
  ready: boolean
  detail: string
}

export interface PredictionBasisReadiness {
  operational: boolean
  approved: boolean
  ready: boolean
  detail: string
}

export interface BackendReadiness {
  http: ComponentReadiness
  database: ComponentReadiness
  worker: ComponentReadiness
  corpus: ComponentReadiness
  model: ComponentReadiness
  prediction_ready: boolean
  prediction_bases: Record<PredictionBasis, PredictionBasisReadiness>
  staged_document_prediction_policy: {
    target_fraction: string
    max_predictions_per_document: number | null
  }
  strongest_ready_basis: PredictionBasis | null
}

export interface BackendDocumentRecord {
  id: string
  filename: string
  sha256: string
  media_type: string
  page_count: number
  status: 'uploaded' | 'extracting' | 'ready' | 'failed' | 'deleted'
  storage_key: string
  visible_date: string | null
  date_provenance: 'visible_text' | 'pdf_metadata_corroborated' | null
  visible_date_evidence: VisibleDateEvidence | null
  created_at: string
  expires_at: string
}

export interface VisibleDateEvidence {
  value: string
  page_number: number
  line_text: string
  words: Array<{
    text: string
    page_number: number
    x: number
    y: number
    width: number
    height: number
    block_id: number
    line_id: number
    source: 'embedded' | 'ocr'
    confidence: number
  }>
  precision: 'day' | 'month'
  parser_version: 'visible-date-v1' | 'visible-date-v2'
}

export interface BackendPassageRecord {
  id: string
  document_id: string
  label: string
  page_number: number
  rects: PassageRect[]
  source: 'manual' | 'detected'
  status: 'marked' | 'context_ready' | 'retrieving' | 'predicting' | 'complete' | 'failed' | 'deleted'
  revision: number
  merged_into: string | null
  split_from: string | null
  created_at: string
  updated_at: string
}

export interface PassageDetectionResult {
  document_id: string
  status: 'detection_ready'
  pages_scanned: number
  coverage_confident: boolean
  uncertain_pages: number[]
  warnings: string[]
  passages: BackendPassageRecord[]
}

export interface VisibleContextSummary {
  passage_id: string
  passage_revision: number
  status: 'context_ready'
  document_date: string
  length_cue: 'a few words' | 'part of a sentence' | 'about a sentence' | 'a paragraph'
  estimated_words: number
  visible_word_count: number
  confirmed_mask_count: number
  serialization_version: 'visible-transcript-v1'
  context_query_status: 'ready' | 'unavailable'
  context_query_term_count: number
  context_query_sha256: string | null
  context_query_version: 'context-query-v1' | null
  context_stopwords_version: string | null
}

export interface DocumentVisibleContextsSummary {
  document_id: string
  status: 'contexts_ready'
  passage_count: number
  contexts: VisibleContextSummary[]
}

export interface AnalysisBlocker {
  component: string
  detail: string
}

export interface AnalysisJobRecord {
  id: string
  passage_id: string
  document_id: string
  passage_revision: number
  prediction_basis: PredictionBasis
  status: 'blocked' | 'queued' | 'running' | 'complete' | 'failed' | 'cancelled'
  stage: 'readiness' | 'query' | 'retrieval' | 'prediction' | 'complete'
  blockers: AnalysisBlocker[]
  error_code: string | null
  error_detail: string | null
  created_at: string
  updated_at: string
}

export interface DocumentAnalysisScheduleResult {
  document_id: string
  accepted_jobs: AnalysisJobRecord[]
  deferred_passage_ids: string[]
  blockers: AnalysisBlocker[]
}

export interface DocumentAnalysisState {
  document_id: string
  jobs: AnalysisJobRecord[]
  staged_prediction_retryable: boolean
}

export interface PassageMutation {
  label?: string
  page: number
  rects: PassageRect[]
}

interface PassageRequestOptions {
  signal?: AbortSignal
  idempotencyKey?: string
}

interface BackendApiErrorOptions {
  status?: number
  code?: string
  cause?: unknown
}

export class BackendApiError extends Error {
  readonly status: number | null
  readonly code: string

  constructor(message: string, options: BackendApiErrorOptions = {}) {
    super(message, { cause: options.cause })
    this.name = 'BackendApiError'
    this.status = options.status ?? null
    this.code = options.code ?? 'backend_error'
  }
}

export interface BackendApi {
  getReadiness(signal?: AbortSignal): Promise<BackendReadiness>
  getDocument(
    documentId: string,
    signal?: AbortSignal,
  ): Promise<BackendDocumentRecord>
  getDocumentContent(
    documentId: string,
    signal?: AbortSignal,
  ): Promise<Blob>
  uploadDocument(file: File, signal?: AbortSignal): Promise<BackendDocumentRecord>
  deleteDocument(documentId: string, signal?: AbortSignal): Promise<void>
  createPassage(
    documentId: string,
    passage: PassageMutation & { label: string },
    options?: PassageRequestOptions,
  ): Promise<BackendPassageRecord>
  updatePassage(
    passageId: string,
    passage: PassageMutation,
    options?: Pick<PassageRequestOptions, 'signal'>,
  ): Promise<BackendPassageRecord>
  deletePassage(
    passageId: string,
    signal?: AbortSignal,
  ): Promise<BackendPassageRecord>
  detectDocumentPassages(
    documentId: string,
    signal?: AbortSignal,
  ): Promise<PassageDetectionResult>
  prepareVisibleContext(
    passageId: string,
    signal?: AbortSignal,
  ): Promise<VisibleContextSummary>
  prepareDocumentContexts(
    documentId: string,
    signal?: AbortSignal,
  ): Promise<DocumentVisibleContextsSummary>
  schedulePassageAnalysis(
    passageId: string,
    expectedRevision: number,
    options: Required<Pick<PassageRequestOptions, 'idempotencyKey'>>
      & Pick<PassageRequestOptions, 'signal'>,
  ): Promise<AnalysisJobRecord>
  scheduleDocumentAnalysis(
    documentId: string,
    options: Required<Pick<PassageRequestOptions, 'idempotencyKey'>>
      & Pick<PassageRequestOptions, 'signal'>
      & {
        expectedPredictionBasis: Extract<
          PredictionBasis,
          | 'best_available_foiarchive_bm25_v1'
          | 'best_available_foiarchive_v1'
          | 'paper_exact_v1'
        >
      },
  ): Promise<DocumentAnalysisScheduleResult>
  getDocumentAnalysis(
    documentId: string,
    signal?: AbortSignal,
    predictionBasis?: PredictionBasis,
  ): Promise<DocumentAnalysisState>
}

export function createBackendApi(fetchImplementation?: typeof fetch): BackendApi {
  const fetchRequest: typeof fetch = (...arguments_) => (
    (fetchImplementation ?? globalThis.fetch)(...arguments_)
  )
  return {
    getReadiness(signal) {
      return requestJson<BackendReadiness>(fetchRequest, '/v1/readiness', { signal })
    },

    getDocument(documentId, signal) {
      return requestJson<BackendDocumentRecord>(
        fetchRequest,
        `/v1/documents/${encodeURIComponent(documentId)}`,
        { signal },
      )
    },

    getDocumentContent(documentId, signal) {
      return requestBlob(
        fetchRequest,
        `/v1/documents/${encodeURIComponent(documentId)}/content`,
        { signal },
      )
    },

    uploadDocument(file, signal) {
      const body = new FormData()
      body.append('file', file, file.name)
      return requestJson<BackendDocumentRecord>(fetchRequest, '/v1/documents', {
        method: 'POST',
        body,
        signal,
      })
    },

    async deleteDocument(documentId, signal) {
      await requestJson<void>(
        fetchRequest,
        `/v1/documents/${encodeURIComponent(documentId)}`,
        { method: 'DELETE', signal },
      )
    },

    createPassage(documentId, passage, options = {}) {
      const headers: Record<string, string> = { 'Content-Type': 'application/json' }
      if (options.idempotencyKey) headers['Idempotency-Key'] = options.idempotencyKey
      return requestJson<BackendPassageRecord>(
        fetchRequest,
        `/v1/documents/${encodeURIComponent(documentId)}/passages`,
        {
          method: 'POST',
          headers,
          body: JSON.stringify({
            label: passage.label,
            page_number: passage.page,
            rects: passage.rects,
          }),
          signal: options.signal,
        },
      )
    },

    updatePassage(passageId, passage, options = {}) {
      return requestJson<BackendPassageRecord>(
        fetchRequest,
        `/v1/passages/${encodeURIComponent(passageId)}`,
        {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            ...(passage.label ? { label: passage.label } : {}),
            page_number: passage.page,
            rects: passage.rects,
          }),
          signal: options.signal,
        },
      )
    },

    deletePassage(passageId, signal) {
      return requestJson<BackendPassageRecord>(
        fetchRequest,
        `/v1/passages/${encodeURIComponent(passageId)}`,
        { method: 'DELETE', signal },
      )
    },

    detectDocumentPassages(documentId, signal) {
      return requestJson<PassageDetectionResult>(
        fetchRequest,
        `/v1/documents/${encodeURIComponent(documentId)}/passages:detect`,
        { method: 'POST', signal },
      )
    },

    prepareVisibleContext(passageId, signal) {
      return requestJson<VisibleContextSummary>(
        fetchRequest,
        `/v1/passages/${encodeURIComponent(passageId)}:prepare-context`,
        { method: 'POST', signal },
      )
    },

    prepareDocumentContexts(documentId, signal) {
      return requestJson<DocumentVisibleContextsSummary>(
        fetchRequest,
        `/v1/documents/${encodeURIComponent(documentId)}:prepare-contexts`,
        { method: 'POST', signal },
      )
    },

    schedulePassageAnalysis(passageId, expectedRevision, options) {
      return requestJson<AnalysisJobRecord>(
        fetchRequest,
        `/v1/passages/${encodeURIComponent(passageId)}/analysis`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Idempotency-Key': options.idempotencyKey,
          },
          body: JSON.stringify({ expected_revision: expectedRevision }),
          signal: options.signal,
        },
      )
    },

    scheduleDocumentAnalysis(documentId, options) {
      return requestJson<DocumentAnalysisScheduleResult>(
        fetchRequest,
        `/v1/documents/${encodeURIComponent(documentId)}/analysis`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Idempotency-Key': options.idempotencyKey,
          },
          body: JSON.stringify({
            expected_prediction_basis: options.expectedPredictionBasis,
          }),
          signal: options.signal,
        },
      )
    },

    getDocumentAnalysis(documentId, signal, predictionBasis) {
      const query = predictionBasis
        ? `?prediction_basis=${encodeURIComponent(predictionBasis)}`
        : ''
      return requestJson<DocumentAnalysisState>(
        fetchRequest,
        `/v1/documents/${encodeURIComponent(documentId)}/analysis${query}`,
        { signal },
      )
    },
  }
}

export interface ReferenceMatch {
  status: 'model_candidate' | 'candidate' | 'needs_review' | 'still_redacted' | 'partial'
  page: number | null
  text: string | null
  revision: number
}

export function matchDocumentReference(documentId: string, file: File, signal: AbortSignal) {
  const body = new FormData()
  body.append('file', file)
  return requestJson<Record<string, ReferenceMatch>>(
    globalThis.fetch, `/v1/documents/${encodeURIComponent(documentId)}:match-reference`,
    { method: 'POST', body, signal, cache: 'no-store' },
  )
}

export interface PassageEvaluationResult {
  id: string
  status: 'queued' | 'running' | 'complete' | 'failed'
  mode: 'provisional' | 'two-judge'
  stage: string
  votes: {
    model: string
    label: 'same' | 'partial' | 'different'
  }[]
  outcome: 'provisional' | 'correct' | 'not_correct' | null
  error: string | null
}

export function requestPassageEvaluation(
  jobId: string, runId: string, signal: AbortSignal, reference?: string,
) {
  const input = `/v1/analysis/${encodeURIComponent(jobId)}/evaluations/${encodeURIComponent(runId)}`
  return requestJson<PassageEvaluationResult>(globalThis.fetch, input, reference === undefined
    ? { signal, cache: 'no-store' }
    : {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ reference }),
        signal,
        cache: 'no-store',
      })
}

async function requestJson<T>(
  fetchImplementation: typeof fetch,
  input: string,
  init: RequestInit,
): Promise<T> {
  let response: Response
  try {
    response = await fetchImplementation(input, init)
  } catch (error) {
    if (isAbortError(error)) throw error
    throw new BackendApiError('The local backend is unavailable.', {
      code: 'backend_unavailable',
      cause: error,
    })
  }

  if (!response.ok) {
    const detail = await readErrorDetail(response)
    throw new BackendApiError(detail.message, {
      status: response.status,
      code: detail.code,
    })
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

async function requestBlob(
  fetchImplementation: typeof fetch,
  input: string,
  init: RequestInit,
): Promise<Blob> {
  let response: Response
  try {
    response = await fetchImplementation(input, init)
  } catch (error) {
    if (isAbortError(error)) throw error
    throw new BackendApiError('The local backend is unavailable.', {
      code: 'backend_unavailable',
      cause: error,
    })
  }
  if (!response.ok) {
    const detail = await readErrorDetail(response)
    throw new BackendApiError(detail.message, {
      status: response.status,
      code: detail.code,
    })
  }
  return response.blob()
}

function isAbortError(error: unknown): boolean {
  return typeof error === 'object'
    && error !== null
    && 'name' in error
    && error.name === 'AbortError'
}

async function readErrorDetail(response: Response): Promise<{ code: string; message: string }> {
  try {
    const body = await response.json() as {
      detail?: string | { code?: string; message?: string }
    }
    if (typeof body.detail === 'string') {
      return { code: 'backend_error', message: body.detail }
    }
    return {
      code: body.detail?.code ?? 'backend_error',
      message: body.detail?.message ?? `Backend request failed (${response.status})`,
    }
  } catch {
    return {
      code: 'backend_error',
      message: `Backend request failed (${response.status})`,
    }
  }
}

export const backendApi = createBackendApi()

export interface PredictionSourceResult {
  sources: { title: string; kind: "direct" | "contextual" }[]
  context_available: boolean
}

export function getPredictionSources(jobId: string, signal: AbortSignal) {
  return requestJson<PredictionSourceResult>(
    globalThis.fetch, `/v1/analysis/${encodeURIComponent(jobId)}/source-support`, { method: "POST", signal },
  )
}
