import { useEffect, useState } from 'react'
import type { Prediction } from '../../types'
import { type PredictionSourceResult, getPredictionSources } from '../../services/backendApi'

export function PredictionSources({ prediction }: { prediction: Prediction }) {
  if (prediction.provenance !== 'model' || !prediction.jobId || prediction.predictionBasis === 'model_only_v1') return null
  return <SourceList key={prediction.jobId} jobId={prediction.jobId} />
}

function SourceList({ jobId }: { jobId: string }) {
  const [open, setOpen] = useState(false)
  const [result, setResult] = useState<PredictionSourceResult | null>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    if (!open || result) return
    const controller = new AbortController()
    setFailed(false)
    getPredictionSources(jobId, controller.signal)
      .then(result => { if (!controller.signal.aborted) setResult(result) })
      .catch(() => { if (!controller.signal.aborted) setFailed(true) })
    return () => controller.abort()
  }, [jobId, open, result])
  return (
    <details className="prediction-sources" onToggle={event => {
      setOpen(event.currentTarget.open)
      if (!event.currentTarget.open && !result?.context_available) setResult(null)
    }}>
      <summary>Sources</summary>
      {result && result.sources.length > 0 && <ul>{result.sources.map((source, index) => (
        <li key={index}>{source.title} ({source.kind === 'direct' ? 'Direct match' : 'Contextual support'})</li>
      ))}</ul>}
      {!result ? <span role="status">{failed ? 'Unavailable' : 'Checking sources…'}</span>
        : !result.context_available ? <span role="status">Context unavailable</span>
        : !result.sources.length && <span>No supporting sources</span>}
    </details>
  )
}
