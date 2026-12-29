import type { Passage, Prediction } from '../../types'
import { predictionProvenanceLabel } from './predictionProvenance'

interface PredictionCardProps {
  passage: Passage
  prediction: Prediction
  onSelect: (passageId: string) => void
  comparison?: React.ReactNode
}

export function PredictionCard({ passage, prediction, onSelect, comparison }: PredictionCardProps) {
  const provenanceLabel = predictionProvenanceLabel(prediction)
  const heading = (
    <>
      <span className="prediction-label">{passage.label}</span>
      <span className="page-label">Page {passage.page}</span>
    </>
  )
  const openLabel = `Open ${passage.label} on page ${passage.page}`
  if (comparison) {
    return (
      <article className="prediction-card comparison-card">
        <button
          className="prediction-card-heading comparison-card-open"
          type="button"
          aria-label={openLabel}
          onClick={() => onSelect(passage.id)}
        >
          {heading}
        </button>
        {comparison}
      </article>
    )
  }
  return (
    <button
      className="prediction-card"
      type="button"
      aria-label={openLabel}
      onClick={() => onSelect(passage.id)}
    >
      <span className="prediction-card-heading">
        {heading}
      </span>
      <span className="prediction-text">{prediction.text}</span>
      {provenanceLabel ? (
        <span className="prediction-provenance">{provenanceLabel}</span>
      ) : null}
    </button>
  )
}
