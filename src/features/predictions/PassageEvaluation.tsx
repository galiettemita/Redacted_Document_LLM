import { useEffect, useState } from 'react'
import { requestPassageEvaluation, type PassageEvaluationResult } from '../../services/backendApi'

interface PassageEvaluationProps {
  jobId?: string
  reference?: string
  referenceVersion: number
}

interface Attempt {
  id: string
  connection: number
  result?: PassageEvaluationResult
  connectionError?: string
}

export function PassageEvaluation({ jobId, reference, referenceVersion }: PassageEvaluationProps) {
  const [attempts, setAttempts] = useState<Record<string, Attempt>>({})
  const key = jobId && reference ? JSON.stringify(['archive', jobId, referenceVersion, reference]) : null
  const attempt = key ? attempts[key] : undefined
  const attemptId = attempt?.id
  const connection = attempt?.connection

  useEffect(() => {
    if (!jobId || !reference || !key || !attemptId) return
    const target = { jobId, reference, key, attemptId }
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined

    async function refresh(start: boolean) {
      try {
        const result = await requestPassageEvaluation(
          target.jobId, target.attemptId, controller.signal, start ? target.reference : undefined,
        )
        if (controller.signal.aborted) return
        setAttempts((current) => ({
          ...current,
          [target.key]: { ...current[target.key], result, connectionError: undefined },
        }))
        if (result.status === 'queued' || result.status === 'running') {
          timer = setTimeout(() => void refresh(false), 1600)
        }
      } catch (error) {
        if (controller.signal.aborted) return
        const connectionError = error instanceof Error ? error.message : 'Could not load the evaluation.'
        setAttempts((current) => ({
          ...current,
          [target.key]: { ...current[target.key], connectionError },
        }))
      }
    }

    void refresh(true)
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [jobId, reference, key, attemptId, connection])

  if (!key) return null
  const result = attempt?.result
  const isFailed = result?.status === 'failed'
  return (
    <section className="passage-evaluation" aria-label="Evaluation">
      {(!attempt || attempt.connectionError || isFailed) && (
        <button
          type="button"
          className="secondary-button"
          onClick={() => setAttempts((current) => ({
            ...current,
            [key]: attempt?.connectionError
              ? { ...attempt, connection: attempt.connection + 1, connectionError: undefined }
              : { id: crypto.randomUUID(), connection: 0 },
          }))}
        >
          {attempt?.connectionError ? 'Reconnect' : isFailed ? 'Retry' : 'Evaluate'}
        </button>
      )}
      {attempt?.connectionError || result?.error ? (
        <p className="evaluation-error" role="alert">{attempt?.connectionError ?? result?.error}</p>
      ) : attempt && result?.status !== 'complete' ? (
        <p className="evaluation-stage" role="status">{result?.stage ?? 'Starting evaluation'}</p>
      ) : null}
      {result && result.votes.length > 0 && (
        <div className="evaluation-result">
          <p className="evaluation-mode">
            {result.mode === 'provisional' ? 'Provisional'
              : result.outcome === 'correct' ? 'Correct'
              : result.outcome === 'not_correct' ? 'Not Confirmed'
              : 'Two Judges'}
          </p>
          {result.votes.map((vote) => (
            <p className="evaluation-vote" key={vote.model}>
              {vote.model.startsWith('gpt-6-sol') ? 'GPT-6 Sol' : 'Claude Opus 5.5'}
              <strong>{vote.label}</strong>
            </p>
          ))}
        </div>
      )}
    </section>
  )
}
