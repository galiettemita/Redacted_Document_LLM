import { createHttpPredictionService } from './httpPredictionService'

function sseResponse(body: BodyInit): Response {
  return new Response(body, {
    headers: { 'Content-Type': 'text/event-stream; charset=utf-8' },
  })
}

const document = {
  id: 'uploaded-1',
  filename: 'archive.pdf',
  source: 'blob:test',
  mode: 'uploaded' as const,
  backendDocumentId: 'document-1',
}

const currentPrediction = [
  'event: passage.prediction',
  'data: {"job_id":"current-job","passage_id":"passage-1","page_number":1,"model":"gpt-6-astra","prediction_basis":"model_only_v1","prediction":"Current result.","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2,"reasoning_tokens":0},"estimated_cost_usd":0.001,"pricing_version":"test"}',
  '',
  '',
].join('\n')

describe('prediction event processor audit findings', () => {
  it('ignores a malformed historical prediction before processing the current run', async () => {
    const historical = [
      'event: passage.prediction',
      'data: {"job_id":"historical-job","passage_id":"removed-passage"}',
      '',
      '',
    ].join('\n')
    const service = createHttpPredictionService(
      vi.fn(async () => sseResponse(historical + currentPrediction)) as typeof fetch,
    )
    const results: string[] = []

    await service.stream(
      document,
      new AbortController().signal,
      (prediction) => results.push(prediction.text),
      {
        jobBases: { 'current-job': 'model_only_v1' },
        jobPassages: { 'current-job': 'passage-1' },
      },
    )

    expect(results).toEqual(['Current result.'])
  })

  it('treats a terminal cancellation as a failed run instead of an empty result', async () => {
    const cancelled = [
      'event: passage.status',
      'data: {"job_id":"current-job","passage_id":"passage-1","status":"cancelled","error_code":"passage_revision_changed","error_detail":"Passage changed during prediction"}',
      '',
      '',
    ].join('\n')
    const service = createHttpPredictionService(
      vi.fn(async () => sseResponse(cancelled)) as typeof fetch,
    )

    await expect(service.stream(
      document,
      new AbortController().signal,
      vi.fn(),
      {
        jobBases: { 'current-job': 'model_only_v1' },
        jobPassages: { 'current-job': 'passage-1' },
      },
    )).rejects.toMatchObject({
      message: 'One or more predictions could not be completed. Select Predict to try again.',
      failedPassageIds: ['passage-1'],
    })
  })

  it('rejects a successful HTML response instead of treating it as an empty SSE stream', async () => {
    const service = createHttpPredictionService(
      vi.fn(async () => new Response('<html>Proxy error</html>', {
        headers: { 'Content-Type': 'text/html' },
      })) as typeof fetch,
    )

    await expect(service.stream(
      document,
      new AbortController().signal,
      vi.fn(),
      {
        jobBases: { 'current-job': 'model_only_v1' },
        jobPassages: { 'current-job': 'passage-1' },
      },
    )).rejects.toThrow(/event stream/i)
  })

  it('retries a transient HTTP failure before giving up on current predictions', async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(new Response('temporarily unavailable', { status: 503 }))
      .mockResolvedValueOnce(sseResponse(currentPrediction))
    const service = createHttpPredictionService(fetchMock as typeof fetch)
    const results: string[] = []

    await service.stream(
      document,
      new AbortController().signal,
      (prediction) => results.push(prediction.text),
      {
        jobBases: { 'current-job': 'model_only_v1' },
        jobPassages: { 'current-job': 'passage-1' },
      },
    )

    expect(fetchMock).toHaveBeenCalledTimes(2)
    expect(results).toEqual(['Current result.'])
  })

  it('rejects an invisible whitespace-only processor error', async () => {
    const body = [
      'event: passage.error',
      'data: {"job_id":"current-job","passage_id":"passage-1","code":"worker_error","detail":"   "}',
      '',
      '',
    ].join('\n')
    const service = createHttpPredictionService(
      vi.fn(async () => sseResponse(body)) as typeof fetch,
    )

    await expect(service.stream(
      document,
      new AbortController().signal,
      vi.fn(),
      { jobBases: { 'current-job': 'model_only_v1' } },
    )).rejects.toThrow(/invalid prediction error event/i)
  })
})
