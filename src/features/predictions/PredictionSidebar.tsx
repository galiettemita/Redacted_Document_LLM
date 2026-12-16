import type { Passage, Prediction, PredictionPhase } from '../../types'
import { PredictionCard } from './PredictionCard'
import { orderedPredictionsForPassages } from './predictionDisplay'
import { SelectedPassage } from './SelectedPassage'

interface PredictionSidebarProps {
  passages: Passage[]
  predictions: Prediction[]
  phase: PredictionPhase
  error: string | null
  activePassageId: string | null
  onSelectPassage: (passageId: string) => void
  onDismissSelection: () => void
  children?: React.ReactNode
  missingPredictionMessage?: string
}

export function PredictionSidebar({
  passages,
  predictions,
  phase,
  error,
  activePassageId,
  onSelectPassage,
  onDismissSelection,
  children,
  missingPredictionMessage,
}: PredictionSidebarProps) {
  const displayPredictions = orderedPredictionsForPassages(passages, predictions)
  const activePassage = passages.find((passage) => passage.id === activePassageId) ?? null
  const activePrediction = displayPredictions.find(
    (prediction) => prediction.passageId === activePassageId,
  ) ?? null
  const visiblePredictions = displayPredictions.filter(
    (prediction) => prediction.passageId !== activePassageId,
  )
  const predictionModel = displayPredictions.find(
    (prediction) => prediction.provenance === 'model',
  )?.model

  return (
    <aside className="prediction-sidebar" aria-label="Passage predictions">
      <div className="sidebar-scroll">
        <SelectedPassage
          passage={activePassage}
          prediction={activePrediction}
          onDismiss={onDismissSelection}
          missingPredictionMessage={missingPredictionMessage}
        />

        <div className="prediction-list-heading">
          <div>
            <h2>Predictions</h2>
            {predictionModel ? (
              <p className="prediction-model-name">{predictionModel}</p>
            ) : null}
          </div>
          {(phase === 'predicting' || phase === 'partial') ? (
            <p className="processing-label"><span aria-hidden="true" />Predicting hidden passages…</p>
          ) : null}
        </div>

        {error ? <p className="sidebar-state is-error" role="alert">{error}</p> : null}
        {phase === 'empty' && displayPredictions.length === 0 ? (
          <p className="sidebar-state">No model predictions are available for this document.</p>
        ) : null}
        {children}
        <div className="prediction-list">
          {visiblePredictions.map((prediction) => {
            const passage = passages.find((item) => item.id === prediction.passageId)
            return passage ? (
              <PredictionCard
                key={prediction.passageId}
                passage={passage}
                prediction={prediction}
                onSelect={onSelectPassage}
              />
            ) : null
          })}
        </div>
      </div>
    </aside>
  )
}
