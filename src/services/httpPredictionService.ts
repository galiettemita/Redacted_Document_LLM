import { PredictionStreamError, type PredictionService } from './predictionService'
import type { Prediction, PredictionBasis } from '../types'

interface PredictionEventPayload {
  job_id: string
  document_id?: string
  passage_id: string
  passage_revision?: number
  page_number: number
  model: string
  prediction_basis: PredictionBasis
  prediction: string
  usage: {
    input_tokens: number
    output_tokens: number
    total_tokens: number
    reasoning_tokens: number
  }
  estimated_cost_usd: number
  pricing_version: string
}

interface ErrorEventPayload {
  job_id: string
  passage_id: string
  code: string
  detail: string
}

interface StatusEventPayload {
  job_id: string
  passage_id: string
  status: 'blocked' | 'queued' | 'running' | 'complete' | 'failed' | 'cancelled'
  error_code: string | null
  error_detail: string | null
}

class PredictionEventError extends PredictionStreamError {}
class RetryablePredictionTransportError extends Error {}
const STREAM_INACTIVITY_TIMEOUT_MS = 45_000
const SAFE_RUN_FAILURE_MESSAGE = (
  'One or more predictions could not be completed. Select Predict to try again.'
)

export function createHttpPredictionService(
  fetchImplementation?: typeof fetch,
  configuration: { inactivityTimeoutMs?: number } = {},
): PredictionService {
  const fetchRequest: typeof fetch = (...arguments_) => (
    (fetchImplementation ?? globalThis.fetch)(...arguments_)
  )
  return {
    async stream(document, signal, onPrediction, options) {
      if (!document.backendDocumentId) {
        throw new Error('A persisted backend document is required for predictions.')
      }
      const eventPath = `/v1/documents/${encodeURIComponent(document.backendDocumentId)}/events`
      const jobIds = Object.keys(options?.jobBases ?? {})
      const url = jobIds.length === 0
        ? eventPath
        : `${eventPath}?${jobIds.map((jobId) => `job_id=${encodeURIComponent(jobId)}`).join('&')}`
      const failures = new Map<string, ErrorEventPayload>()
      let lastEventId: string | null = null
      let reconnects = 0
      while (true) {
        try {
          const headers: Record<string, string> = { Accept: 'text/event-stream' }
          if (lastEventId !== null) headers['Last-Event-ID'] = lastEventId
          const response = await fetchRequest(url, { headers, signal })
          if (!response.ok) {
            const message = `The prediction event stream failed (${response.status}).`
            if (isTransientStatus(response.status)) {
              throw new RetryablePredictionTransportError(message)
            }
            throw new PredictionEventError(message)
          }
          const mediaType = response.headers.get('Content-Type')
            ?.split(';', 1)[0]
            .trim()
            .toLowerCase()
          if (mediaType !== 'text/event-stream') {
            throw new PredictionEventError(
              'The prediction event stream returned an invalid content type.',
            )
          }
          if (!response.body) {
            throw new PredictionEventError(
              'The prediction event stream returned no body.',
            )
          }
          await readEventStream(response.body, signal, (id, event, data) => {
            if (id !== null) lastEventId = id
            if (event === 'passage.prediction') {
              const value = parseEventData(data, 'prediction')
              const jobId = eventJobId(value, 'prediction')
              if (!belongsToRun(jobId, options?.jobBases)) return
              const payload = parsePrediction(value)
              const expectedBasis = options?.jobBases?.[payload.job_id]
              if (expectedBasis && payload.prediction_basis !== expectedBasis) {
                throw new PredictionEventError(
                  'The prediction basis changed after scheduling.',
                )
              }
              const expectedPassage = options?.jobPassages?.[payload.job_id]
              if (expectedPassage && payload.passage_id !== expectedPassage) {
                throw new PredictionEventError(
                  'The prediction passage changed after scheduling.',
                )
              }
              const expectedRevision = options?.jobRevisions?.[payload.job_id]
              if (expectedRevision !== undefined && (
                payload.document_id !== document.backendDocumentId
                || payload.passage_revision !== expectedRevision
              )) {
                throw new PredictionEventError(
                  'The prediction document or passage revision changed after scheduling.',
                )
              }
              onPrediction({
                passageId: payload.passage_id,
                page: payload.page_number,
                model: displayModelName(payload.model),
                text: payload.prediction.trim(),
                provenance: 'model',
                predictionBasis: payload.prediction_basis,
                jobId: payload.job_id,
                usage: {
                  inputTokens: payload.usage.input_tokens,
                  outputTokens: payload.usage.output_tokens,
                  totalTokens: payload.usage.total_tokens,
                  reasoningTokens: payload.usage.reasoning_tokens,
                  estimatedCostUsd: payload.estimated_cost_usd,
                  pricingVersion: payload.pricing_version,
                },
              })
            } else if (event === 'passage.error') {
              const value = parseEventData(data, 'prediction error')
              const jobId = eventJobId(value, 'prediction error')
              if (!belongsToRun(jobId, options?.jobBases)) return
              const payload = parseError(value)
              failures.set(`${payload.job_id}:${payload.code}`, payload)
            } else if (event === 'passage.status') {
              const value = parseEventData(data, 'prediction status')
              const jobId = eventJobId(value, 'prediction status')
              if (!belongsToRun(jobId, options?.jobBases)) return
              const failure = parseTerminalStatus(value)
              if (failure) failures.set(`${failure.job_id}:${failure.code}`, failure)
            }
          }, configuration.inactivityTimeoutMs ?? STREAM_INACTIVITY_TIMEOUT_MS)
          if (failures.size > 0) {
            const values = [...failures.values()]
            const failedPassageIds = [...new Set(
              values.map((failure) => failure.passage_id),
            )]
            if (values.some((failure) => failure.code === 'spend_cap_exceeded')) {
              throw new PredictionEventError(
                'More predictions are unavailable under the current spending limit.',
                { retryable: false, failedPassageIds },
              )
            }
            throw new PredictionEventError(
              SAFE_RUN_FAILURE_MESSAGE,
              { failedPassageIds },
            )
          }
          return
        } catch (error) {
          if (isAbortError(error) || error instanceof PredictionEventError) throw error
          reconnects += 1
          if (reconnects > 3) {
            throw new Error('The prediction event stream is unavailable.', { cause: error })
          }
          await abortableDelay(50, signal)
        }
      }
    },
  }
}

async function readEventStream(
  body: ReadableStream<Uint8Array>,
  signal: AbortSignal,
  onEvent: (id: string | null, event: string, data: string) => void,
  inactivityTimeoutMs: number,
): Promise<void> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let completed = false
  try {
    while (true) {
      if (signal.aborted) throw new DOMException('Prediction stream aborted.', 'AbortError')
      const { done, value } = await readStreamChunk(
        reader,
        signal,
        inactivityTimeoutMs,
      )
      buffer += decoder.decode(value, { stream: !done }).replaceAll('\r\n', '\n')
      let boundary = buffer.indexOf('\n\n')
      while (boundary >= 0) {
        const frame = buffer.slice(0, boundary)
        buffer = buffer.slice(boundary + 2)
        emitFrame(frame, onEvent)
        boundary = buffer.indexOf('\n\n')
      }
      if (done) {
        completed = true
        break
      }
    }
    if (buffer.trim()) emitFrame(buffer, onEvent)
  } finally {
    if (!completed) {
      await reader.cancel().catch(() => undefined)
    }
    reader.releaseLock()
  }
}

function readStreamChunk(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  signal: AbortSignal,
  inactivityTimeoutMs: number,
): Promise<ReadableStreamReadResult<Uint8Array>> {
  return new Promise((resolve, reject) => {
    let settled = false
    const finish = (
      action: () => void,
    ) => {
      if (settled) return
      settled = true
      globalThis.clearTimeout(timeout)
      signal.removeEventListener('abort', onAbort)
      action()
    }
    const onAbort = () => finish(() => {
      reject(new DOMException('Prediction stream aborted.', 'AbortError'))
    })
    const timeout = globalThis.setTimeout(() => finish(() => {
      reject(new RetryablePredictionTransportError(
        'The prediction event stream stopped responding.',
      ))
    }), inactivityTimeoutMs)
    signal.addEventListener('abort', onAbort, { once: true })
    void reader.read().then(
      (result) => finish(() => resolve(result)),
      (error: unknown) => finish(() => reject(error)),
    )
  })
}

function emitFrame(
  frame: string,
  onEvent: (id: string | null, event: string, data: string) => void,
): void {
  if (!frame || frame.startsWith(':')) return
  let id: string | null = null
  let event = 'message'
  const data: string[] = []
  for (const line of frame.split('\n')) {
    if (line.startsWith('id:')) id = line.slice(3).trimStart()
    if (line.startsWith('event:')) event = line.slice(6).trimStart()
    if (line.startsWith('data:')) data.push(line.slice(5).trimStart())
  }
  if (data.length) onEvent(id, event, data.join('\n'))
}

function parseEventData(data: string, eventName: string): unknown {
  try {
    return JSON.parse(data)
  } catch (error) {
    throw new PredictionEventError(
      `The backend returned an invalid ${eventName} event.`,
      { cause: error },
    )
  }
}

function eventJobId(value: unknown, eventName: string): string {
  if (
    typeof value !== 'object'
    || value === null
    || !('job_id' in value)
    || typeof value.job_id !== 'string'
    || !value.job_id.trim()
  ) {
    throw new PredictionEventError(
      `The backend returned an invalid ${eventName} event.`,
    )
  }
  return value.job_id
}

function parsePrediction(value: unknown): PredictionEventPayload {
  if (
    typeof value !== 'object'
    || value === null
    || !('passage_id' in value)
    || !('job_id' in value)
    || typeof value.job_id !== 'string'
    || !value.job_id.trim()
    || typeof value.passage_id !== 'string'
    || !value.passage_id.trim()
    || value.passage_id !== value.passage_id.trim()
    || !('page_number' in value)
    || typeof value.page_number !== 'number'
    || !Number.isInteger(value.page_number)
    || value.page_number < 1
    || !('model' in value)
    || typeof value.model !== 'string'
    || !value.model.trim()
    || !('prediction_basis' in value)
    || !isPredictionBasis(value.prediction_basis)
    || !('prediction' in value)
    || typeof value.prediction !== 'string'
    || !value.prediction.trim()
    || !('usage' in value)
    || !isUsage(value.usage)
    || !('estimated_cost_usd' in value)
    || typeof value.estimated_cost_usd !== 'number'
    || value.estimated_cost_usd < 0
    || !('pricing_version' in value)
    || typeof value.pricing_version !== 'string'
    || !value.pricing_version
  ) {
    throw new PredictionEventError('The backend returned an invalid prediction event.')
  }
  return value as PredictionEventPayload
}

function isPredictionBasis(value: unknown): value is PredictionBasis {
  return value === 'model_only_v1'
    || value === 'best_available_foiarchive_bm25_v1'
    || value === 'best_available_foiarchive_v1'
    || value === 'paper_exact_v1'
}

function isUsage(value: unknown): value is PredictionEventPayload['usage'] {
  if (typeof value !== 'object' || value === null) return false
  return [
    'input_tokens',
    'output_tokens',
    'total_tokens',
    'reasoning_tokens',
  ].every((field) => (
    field in value
    && typeof value[field as keyof typeof value] === 'number'
    && Number.isInteger(value[field as keyof typeof value])
    && value[field as keyof typeof value] >= 0
  ))
}

function parseError(value: unknown): ErrorEventPayload {
  if (
    typeof value !== 'object'
    || value === null
    || !('job_id' in value)
    || typeof value.job_id !== 'string'
    || !value.job_id.trim()
    || !('passage_id' in value)
    || typeof value.passage_id !== 'string'
    || !value.passage_id.trim()
    || !('code' in value)
    || typeof value.code !== 'string'
    || !value.code.trim()
    || !('detail' in value)
    || typeof value.detail !== 'string'
    || !value.detail.trim()
  ) {
    throw new PredictionEventError('The backend returned an invalid prediction error event.')
  }
  return {
    job_id: value.job_id.trim(),
    passage_id: value.passage_id.trim(),
    code: value.code.trim(),
    detail: value.detail.trim(),
  }
}

function parseTerminalStatus(value: unknown): ErrorEventPayload | null {
  if (
    typeof value !== 'object'
    || value === null
    || !('job_id' in value)
    || typeof value.job_id !== 'string'
    || !value.job_id.trim()
    || !('status' in value)
    || ![
      'blocked',
      'queued',
      'running',
      'complete',
      'failed',
      'cancelled',
    ].includes(String(value.status))
  ) {
    throw new PredictionEventError(
      'The backend returned an invalid prediction status event.',
    )
  }
  const payload = value as unknown as StatusEventPayload
  if (payload.status !== 'blocked'
    && payload.status !== 'failed'
    && payload.status !== 'cancelled') return null
  if (
    typeof payload.passage_id !== 'string'
    || !payload.passage_id.trim()
    || typeof payload.error_code !== 'string'
    || !payload.error_code.trim()
    || typeof payload.error_detail !== 'string'
    || !payload.error_detail.trim()
  ) {
    throw new PredictionEventError(
      'The backend returned an invalid prediction status event.',
    )
  }
  return {
    job_id: payload.job_id.trim(),
    passage_id: payload.passage_id.trim(),
    code: payload.error_code.trim(),
    detail: payload.error_detail.trim(),
  }
}

function isTransientStatus(status: number): boolean {
  return status === 408 || status === 425 || status === 429 || status >= 500
}

function belongsToRun(
  jobId: string,
  allowed: Readonly<Record<string, PredictionBasis>> | undefined,
): boolean {
  return allowed === undefined || Object.prototype.hasOwnProperty.call(allowed, jobId)
}

function displayModelName(model: string): string {
  const normalized = model.trim()
  return normalized === 'gpt-6-astra' ? 'GPT-6 Astra' : normalized
}

function isAbortError(error: unknown): boolean {
  return typeof error === 'object'
    && error !== null
    && 'name' in error
    && error.name === 'AbortError'
}

function abortableDelay(milliseconds: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException('Prediction stream aborted.', 'AbortError'))
      return
    }
    const onAbort = () => {
      globalThis.clearTimeout(timeout)
      reject(new DOMException('Prediction stream aborted.', 'AbortError'))
    }
    const timeout = globalThis.setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      resolve()
    }, milliseconds)
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

export type { Prediction }
