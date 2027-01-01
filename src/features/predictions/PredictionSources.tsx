import { useEffect, useState } from 'react'
import type { Prediction } from '../../types'
import { getPredictionSources } from '../../services/backendApi'

export function PredictionSources({ prediction }: { prediction: Prediction }) {
  if (prediction.provenance !== 'model' || !prediction.jobId || prediction.predictionBasis === 'model_only_v1') return null
  return <SourceList key={prediction.jobId} jobId={prediction.jobId} />
}

function SourceList({ jobId }: { jobId: string }) {
  const [open, setOpen] = useState(false)
  const [titles, setTitles] = useState<string[] | null>(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    if (!open || titles) return
    const controller = new AbortController()
    setFailed(false)
    getPredictionSources(jobId, controller.signal)
      .then(result => { if (!controller.signal.aborted) setTitles(result) })
      .catch(() => { if (!controller.signal.aborted) setFailed(true) })
    return () => controller.abort()
  }, [jobId, open, titles])
  return (
    <details className="prediction-sources" onToggle={event => setOpen(event.currentTarget.open)}>
      <summary>Sources</summary>
      {titles?.length ? <ul>{titles.map((title, index) => <li key={index}>{title}</li>)}</ul>
        : <span role="status">{failed ? 'Unavailable' : titles ? 'No direct match' : 'Loading…'}</span>}
    </details>
  )
}
