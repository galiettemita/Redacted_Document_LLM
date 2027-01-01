import { PredictionSources } from './PredictionSources'
import type { Passage, Prediction } from '../../types'
import { predictionProvenanceLabel } from './predictionProvenance'

interface SelectedPassageProps {
  passage: Passage | null
  prediction: Prediction | null
  onDismiss: () => void
  onOpenPrediction?: () => void
  missingPredictionMessage?: string
  comparison?: React.ReactNode
  evaluation?: React.ReactNode
}

export function SelectedPassage({
  passage,
  prediction,
  onDismiss,
  onOpenPrediction,
  missingPredictionMessage = 'Prediction is still processing…',
  comparison,
  evaluation,
}: SelectedPassageProps) {
  const provenanceLabel = prediction ? predictionProvenanceLabel(prediction) : null
  return (
    <section className="selected-passage" aria-labelledby="selected-passage-heading">
      <div className="selected-heading-row">
        <h2 id="selected-passage-heading">Selected passage</h2>
        {passage ? (
          <button className="dismiss-selection" type="button" aria-label="Dismiss selected passage" onClick={onDismiss}>
            ×
          </button>
        ) : null}
      </div>
      {passage ? (
        <div className="selected-content">
          <div className="prediction-card-heading">
            <span className="prediction-label">{passage.label}</span>
            <span className="page-label">Page {passage.page}</span>
          </div>
          {comparison ?? (prediction ? (
            <>
              {onOpenPrediction ? (
                <button
                  className="prediction-text prediction-text-button"
                  type="button"
                  title="Show redaction"
                  onClick={onOpenPrediction}
                >
                  {prediction.text}
                </button>
              ) : (
                <p className="prediction-text">{prediction.text}</p>
              )}
              {provenanceLabel ? (
                <p className="prediction-provenance">{provenanceLabel}</p>
              ) : null}
            </>
          ) : (
            <p className="selected-empty">{missingPredictionMessage}</p>
          ))}
          {prediction && <PredictionSources prediction={prediction} />}
        </div>
      ) : (
        <p className="selected-empty">Hover over or select a redacted passage to inspect its prediction.</p>
      )}
      {evaluation}
    </section>
  )
}
