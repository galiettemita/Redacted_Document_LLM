import { createHttpPredictionService } from './httpPredictionService'
import { PredictionStreamError } from './predictionService'

function sseResponse(body: BodyInit): Response {
  return new Response(body, {
    headers: { 'Content-Type': 'text/event-stream; charset=utf-8' },
  })
}

describe('createHttpPredictionService', () => {
  it('maps a replayable SSE prediction to the real passage ID', async () => {
    const body = [
      'id: 4',
      'event: passage.status',
      'data: {"job_id":"job-1","passage_id":"passage-1","status":"running","error_code":null,"error_detail":null}',
      '',
      'id: 5',
      'event: passage.prediction',
      'data: {"job_id":"job-1","passage_id":"passage-1","page_number":2,"model":"gpt-6-astra","prediction_basis":"model_only_v1","prediction":"Recovered archival sentence.","usage":{"input_tokens":2000,"output_tokens":120,"total_tokens":2120,"reasoning_tokens":30},"estimated_cost_usd":0.026,"pricing_version":"2026-11-13"}',
      '',
      '',
    ].join('\n')
    const fetchMock = vi.fn(async () => new Response(body, {
      status: 200,
      headers: { 'Content-Type': 'text/event-stream' },
    }))
    const service = createHttpPredictionService(fetchMock as typeof fetch)
    const predictions: unknown[] = []

    await service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      (prediction) => predictions.push(prediction),
      { jobBases: { 'job-1': 'model_only_v1' } },
    )

    expect(fetchMock).toHaveBeenCalledWith(
      '/v1/documents/document-1/events?job_id=job-1',
      expect.objectContaining({
        headers: { Accept: 'text/event-stream' },
      }),
    )
    expect(predictions).toEqual([{
      jobId: 'job-1',
      passageId: 'passage-1',
      page: 2,
      model: 'GPT-6 Astra',
      text: 'Recovered archival sentence.',
      provenance: 'model',
      predictionBasis: 'model_only_v1',
      usage: {
        inputTokens: 2000,
        outputTokens: 120,
        totalTokens: 2120,
        reasoningTokens: 30,
        estimatedCostUsd: 0.026,
        pricingVersion: '2026-11-13',
      },
    }])
  })

  it('ignores prediction events from an older run of the same document', async () => {
    const body = [
      'event: passage.prediction',
      'data: {"job_id":"old-job","passage_id":"passage-1","page_number":1,"model":"gpt-6-astra","prediction_basis":"paper_exact_v1","prediction":"Stale result.","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2,"reasoning_tokens":0},"estimated_cost_usd":0.001,"pricing_version":"test"}',
      '',
      'event: passage.prediction',
      'data: {"job_id":"new-job","passage_id":"passage-1","page_number":1,"model":"gpt-6-astra","prediction_basis":"paper_exact_v1","prediction":"Current result.","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2,"reasoning_tokens":0},"estimated_cost_usd":0.001,"pricing_version":"test"}',
      '',
      '',
    ].join('\n')
    const service = createHttpPredictionService(vi.fn(async () => sseResponse(body)) as typeof fetch)
    const results: string[] = []

    await service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      (prediction) => results.push(prediction.text),
      { jobBases: { 'new-job': 'paper_exact_v1' } },
    )

    expect(results).toEqual(['Current result.'])
  })

  it('accepts the staged BM25 basis only when it matches the scheduled job', async () => {
    const body = [
      'event: passage.prediction',
      'data: {"job_id":"job-1","passage_id":"passage-1","page_number":1,"model":"gpt-6-astra","prediction_basis":"best_available_foiarchive_bm25_v1","prediction":"Evidence-bound result.","usage":{"input_tokens":100,"output_tokens":10,"total_tokens":110,"reasoning_tokens":0},"estimated_cost_usd":0.002,"pricing_version":"test"}',
      '',
      '',
    ].join('\n')
    const service = createHttpPredictionService(
      vi.fn(async () => sseResponse(body)) as typeof fetch,
    )
    const predictions: unknown[] = []

    await service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      (prediction) => predictions.push(prediction),
      { jobBases: { 'job-1': 'best_available_foiarchive_bm25_v1' } },
    )

    expect(predictions).toEqual([
      expect.objectContaining({
        text: 'Evidence-bound result.',
        predictionBasis: 'best_available_foiarchive_bm25_v1',
      }),
    ])
  })

  it('rejects malformed prediction events instead of displaying them', async () => {
    const fetchMock = vi.fn(async () => new Response(
      'event: passage.prediction\ndata: {"passage_id":"passage-1"}\n\n',
      { status: 200, headers: { 'Content-Type': 'text/event-stream' } },
    ))
    const service = createHttpPredictionService(fetchMock as typeof fetch)

    await expect(service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      vi.fn(),
    )).rejects.toThrow('invalid prediction event')
  })

  it.each(['', '   '])('rejects an empty model name %j', async (model) => {
    const event = [
      'event: passage.prediction',
      `data: ${JSON.stringify({
        job_id: 'job-1',
        passage_id: 'passage-1',
        page_number: 1,
        model,
        prediction_basis: 'model_only_v1',
        prediction: 'Unsafe result.',
        usage: {
          input_tokens: 1,
          output_tokens: 1,
          total_tokens: 2,
          reasoning_tokens: 0,
        },
        estimated_cost_usd: 0.001,
        pricing_version: 'test',
      })}`,
      '',
      '',
    ].join('\n')
    const service = createHttpPredictionService(
      vi.fn(async () => sseResponse(event)) as typeof fetch,
    )
    const onPrediction = vi.fn()

    await expect(service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      onPrediction,
      { jobBases: { 'job-1': 'model_only_v1' } },
    )).rejects.toThrow('invalid prediction event')
    expect(onPrediction).not.toHaveBeenCalled()
  })

  it.each(['', '   '])('rejects an empty passage ID %j', async (passageId) => {
    const event = [
      'event: passage.prediction',
      `data: ${JSON.stringify({
        job_id: 'job-1',
        passage_id: passageId,
        page_number: 1,
        model: 'gpt-6-astra',
        prediction_basis: 'model_only_v1',
        prediction: 'Result with no display target.',
        usage: {
          input_tokens: 1,
          output_tokens: 1,
          total_tokens: 2,
          reasoning_tokens: 0,
        },
        estimated_cost_usd: 0.001,
        pricing_version: 'test',
      })}`,
      '',
      '',
    ].join('\n')
    const service = createHttpPredictionService(
      vi.fn(async () => sseResponse(event)) as typeof fetch,
    )
    const onPrediction = vi.fn()

    await expect(service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      onPrediction,
      { jobBases: { 'job-1': 'model_only_v1' } },
    )).rejects.toThrow('invalid prediction event')
    expect(onPrediction).not.toHaveBeenCalled()
  })

  it('trims outer model output whitespace while preserving paragraphs', async () => {
    const event = [
      'event: passage.prediction',
      `data: ${JSON.stringify({
        job_id: 'job-1',
        passage_id: 'passage-1',
        page_number: 1,
        model: ' gpt-6-astra ',
        prediction_basis: 'model_only_v1',
        prediction: '\n  First paragraph.\n\nSecond paragraph.  \n',
        usage: {
          input_tokens: 1,
          output_tokens: 1,
          total_tokens: 2,
          reasoning_tokens: 0,
        },
        estimated_cost_usd: 0.001,
        pricing_version: 'test',
      })}`,
      '',
      '',
    ].join('\n')
    const service = createHttpPredictionService(
      vi.fn(async () => sseResponse(event)) as typeof fetch,
    )
    const onPrediction = vi.fn()

    await service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      onPrediction,
      { jobBases: { 'job-1': 'model_only_v1' } },
    )

    expect(onPrediction).toHaveBeenCalledWith(expect.objectContaining({
      model: 'GPT-6 Astra',
      text: 'First paragraph.\n\nSecond paragraph.',
    }))
  })

  it.each([
    ['missing', ''],
    ['unknown', ',"prediction_basis":"experimental_v2"'],
  ])('rejects a %s prediction basis instead of guessing provenance', async (_name, basis) => {
    const event = `event: passage.prediction\ndata: {"job_id":"job-1","passage_id":"passage-1","page_number":1,"model":"gpt-6-astra"${basis},"prediction":"Unsafe result.","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2,"reasoning_tokens":0},"estimated_cost_usd":0.001,"pricing_version":"test"}\n\n`
    const service = createHttpPredictionService(
      vi.fn(async () => sseResponse(event)) as typeof fetch,
    )

    await expect(service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      vi.fn(),
    )).rejects.toThrow('invalid prediction event')
  })

  it('rejects a recognized basis that differs from the scheduled job', async () => {
    const event = [
      'event: passage.prediction',
      'data: {"job_id":"job-1","passage_id":"passage-1","page_number":1,"model":"gpt-6-astra","prediction_basis":"paper_exact_v1","prediction":"Mismatched result.","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2,"reasoning_tokens":0},"estimated_cost_usd":0.001,"pricing_version":"test"}',
      '',
      '',
    ].join('\n')
    const service = createHttpPredictionService(
      vi.fn(async () => sseResponse(event)) as typeof fetch,
    )
    const onPrediction = vi.fn()

    await expect(service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      onPrediction,
      { jobBases: { 'job-1': 'model_only_v1' } },
    )).rejects.toThrow('prediction basis changed')
    expect(onPrediction).not.toHaveBeenCalled()
  })

  it('rejects a result whose passage differs from the scheduled job', async () => {
    const event = [
      'event: passage.prediction',
      'data: {"job_id":"job-1","passage_id":"passage-2","page_number":2,"model":"gpt-6-astra","prediction_basis":"model_only_v1","prediction":"Wrongly attributed result.","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2,"reasoning_tokens":0},"estimated_cost_usd":0.001,"pricing_version":"test"}',
      '',
      '',
    ].join('\n')
    const service = createHttpPredictionService(
      vi.fn(async () => sseResponse(event)) as typeof fetch,
    )
    const onPrediction = vi.fn()

    await expect(service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      onPrediction,
      {
        jobBases: { 'job-1': 'model_only_v1' },
        jobPassages: { 'job-1': 'passage-1' },
      },
    )).rejects.toThrow('prediction passage changed')
    expect(onPrediction).not.toHaveBeenCalled()
  })

  it.each([
    ['different document', 'document-2', 7],
    ['old passage revision', 'document-1', 6],
  ])('rejects a result for a %s', async (_case, documentId, passageRevision) => {
    const event = [
      'event: passage.prediction',
      `data: ${JSON.stringify({
        job_id: 'job-1',
        document_id: documentId,
        passage_id: 'passage-1',
        passage_revision: passageRevision,
        page_number: 1,
        model: 'gpt-6-astra',
        prediction_basis: 'model_only_v1',
        prediction: 'Wrongly attributed result.',
        usage: {
          input_tokens: 1,
          output_tokens: 1,
          total_tokens: 2,
          reasoning_tokens: 0,
        },
        estimated_cost_usd: 0.001,
        pricing_version: 'test',
      })}`,
      '',
      '',
    ].join('\n')
    const service = createHttpPredictionService(
      vi.fn(async () => sseResponse(event)) as typeof fetch,
    )
    const onPrediction = vi.fn()

    await expect(service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      onPrediction,
      {
        jobBases: { 'job-1': 'model_only_v1' },
        jobPassages: { 'job-1': 'passage-1' },
        jobRevisions: { 'job-1': 7 },
      },
    )).rejects.toThrow('document or passage revision changed')
    expect(onPrediction).not.toHaveBeenCalled()
  })

  it('reports worker error events after consuming the terminal stream', async () => {
    const body = [
      'id: 8',
      'event: passage.error',
      'data: {"job_id":"job-1","passage_id":"passage-1","code":"rate_limited","detail":"Provider retry budget was exhausted"}',
      '',
      '',
    ].join('\n')
    const service = createHttpPredictionService(
      vi.fn(async () => sseResponse(body)) as typeof fetch,
    )

    await expect(service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      vi.fn(),
      { jobBases: { 'job-1': 'model_only_v1' } },
    )).rejects.toMatchObject({
      message: 'One or more predictions could not be completed. Select Predict to try again.',
      failedPassageIds: ['passage-1'],
    })
  })

  it('reports a terminal failure only once when status and error events describe the same cause', async () => {
    const body = [
      'event: passage.error',
      'data: {"job_id":"job-1","passage_id":"passage-1","code":"rate_limited","detail":"Provider retry budget was exhausted"}',
      '',
      'event: passage.status',
      'data: {"job_id":"job-1","passage_id":"passage-1","status":"failed","error_code":"rate_limited","error_detail":"Provider retry budget was exhausted"}',
      '',
      '',
    ].join('\n')
    const service = createHttpPredictionService(
      vi.fn(async () => sseResponse(body)) as typeof fetch,
    )

    const failure = await service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      vi.fn(),
      { jobBases: { 'job-1': 'model_only_v1' } },
    ).catch((error: unknown) => error)

    expect(failure).toMatchObject({
      message: 'One or more predictions could not be completed. Select Predict to try again.',
      failedPassageIds: ['passage-1'],
    })
    expect(String(failure)).not.toContain('Provider retry budget')
  })

  it('maps spend-cap exhaustion to a neutral non-retryable stream error', async () => {
    const body = [
      'event: passage.error',
      'data: {"job_id":"job-1","passage_id":"passage-1","code":"spend_cap_exceeded","detail":"spend_cap_microusd=20000000"}',
      '',
      '',
    ].join('\n')
    const service = createHttpPredictionService(
      vi.fn(async () => sseResponse(body)) as typeof fetch,
    )

    const failure = await service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      vi.fn(),
      { jobBases: { 'job-1': 'best_available_foiarchive_bm25_v1' } },
    ).catch((error: unknown) => error)

    expect(failure).toBeInstanceOf(PredictionStreamError)
    expect(failure).toMatchObject({
      message: 'More predictions are unavailable under the current spending limit.',
      retryable: false,
      failedPassageIds: ['passage-1'],
    })
  })

  it('reconnects when an event stream stops producing data', async () => {
    const stalled = new ReadableStream<Uint8Array>({
      start() {},
    })
    const completed = [
      'event: passage.prediction',
      'data: {"job_id":"job-1","passage_id":"passage-1","page_number":1,"model":"gpt-6-astra","prediction_basis":"model_only_v1","prediction":"Recovered after reconnect.","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2,"reasoning_tokens":0},"estimated_cost_usd":0.001,"pricing_version":"test"}',
      '',
      '',
    ].join('\n')
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(sseResponse(stalled))
      .mockResolvedValueOnce(sseResponse(completed))
    const service = createHttpPredictionService(fetchMock as typeof fetch, {
      inactivityTimeoutMs: 10,
    })
    const results: string[] = []

    const stream = service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      (prediction) => results.push(prediction.text),
      { jobBases: { 'job-1': 'model_only_v1' } },
    )
    await stream

    expect(fetchMock).toHaveBeenCalledTimes(2)
    expect(results).toEqual(['Recovered after reconnect.'])
  })

  it('fails fast on a permanent HTTP response', async () => {
    const fetchMock = vi.fn(async () => new Response('not found', { status: 404 }))
    const service = createHttpPredictionService(fetchMock as typeof fetch)

    await expect(service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      vi.fn(),
    )).rejects.toThrow('event stream failed (404)')
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it('stops a transient-response retry when the caller aborts', async () => {
    const controller = new AbortController()
    const fetchMock = vi.fn(async () => {
      queueMicrotask(() => controller.abort())
      return new Response('temporarily unavailable', { status: 503 })
    })
    const service = createHttpPredictionService(fetchMock as typeof fetch)

    await expect(service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      controller.signal,
      vi.fn(),
    )).rejects.toMatchObject({ name: 'AbortError' })
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it('resumes a dropped stream from its last event ID', async () => {
    let pullCount = 0
    const interrupted = new ReadableStream<Uint8Array>({
      pull(controller) {
        pullCount += 1
        if (pullCount === 1) {
          controller.enqueue(new TextEncoder().encode([
            'id: 11',
            'event: passage.status',
            'data: {"job_id":"job-1","status":"running"}',
            '',
            '',
          ].join('\n')))
        } else {
          controller.error(new Error('connection dropped'))
        }
      },
    })
    const completed = [
      'id: 12',
      'event: passage.prediction',
      'data: {"job_id":"job-1","passage_id":"passage-1","page_number":1,"model":"gpt-6-astra","prediction_basis":"best_available_foiarchive_v1","prediction":"Resumed result.","usage":{"input_tokens":1,"output_tokens":1,"total_tokens":2,"reasoning_tokens":0},"estimated_cost_usd":0.001,"pricing_version":"test"}',
      '',
      '',
    ].join('\n')
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(sseResponse(interrupted))
      .mockResolvedValueOnce(sseResponse(completed))
    const service = createHttpPredictionService(fetchMock as typeof fetch)
    const results: string[] = []

    await service.stream(
      {
        id: 'uploaded-1',
        filename: 'archive.pdf',
        source: 'blob:test',
        mode: 'uploaded',
        backendDocumentId: 'document-1',
      },
      new AbortController().signal,
      (prediction) => results.push(prediction.text),
      { jobBases: { 'job-1': 'best_available_foiarchive_v1' } },
    )

    expect(fetchMock).toHaveBeenNthCalledWith(
      2,
      '/v1/documents/document-1/events?job_id=job-1',
      expect.objectContaining({
        headers: {
          Accept: 'text/event-stream',
          'Last-Event-ID': '11',
        },
      }),
    )
    expect(results).toEqual(['Resumed result.'])
  })
})
