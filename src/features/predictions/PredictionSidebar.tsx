import { Fragment, useEffect, useState } from 'react'
import { matchDocumentReference } from '../../services/backendApi'
import type { ReferenceMatch } from '../../services/backendApi'
import type { Passage, Prediction, PredictionPhase } from '../../types'
import { GroundTruthUpload } from '../upload/GroundTruthUpload'
import { PassageEvaluation } from './PassageEvaluation'
import { PredictionCard } from './PredictionCard'
import { orderedPredictionsForPassages } from './predictionDisplay'
import { predictionProvenanceLabel } from './predictionProvenance'
import { ComparisonResult } from './ReferenceComparison'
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
  comparisonScope?: string
  referenceReady?: boolean
  referenceFile?: File | null
  onReferenceChange?: (file: File | null) => void
}

interface ReferenceState {
  file: File | null
  version: number
  scope: string | null
  matches?: Record<string, ReferenceMatch> | null
  confirmed: Record<string, string>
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
  comparisonScope,
  referenceReady = true,
  referenceFile = null,
  onReferenceChange,
}: PredictionSidebarProps) {
  const [split, setSplit] = useState(50)
  const scope = comparisonScope && referenceFile
    ? JSON.stringify([comparisonScope, passages.map(({ id, page, rects }) => [id, page, rects])])
    : null
  const [reference, setReference] = useState<ReferenceState>({
    file: referenceFile, version: 0, scope, confirmed: {},
  })
  const displayPredictions = orderedPredictionsForPassages(passages, predictions)
  const activePassage = passages.find((passage) => passage.id === activePassageId) ?? null
  const activePrediction = displayPredictions.find(
    (prediction) => prediction.passageId === activePassageId,
  ) ?? null
  const visiblePredictions = displayPredictions.filter(
    (prediction) => prediction.passageId !== activePassageId,
  )
  const activeJob = savedJobId(activePrediction)
  if (reference.file !== referenceFile || reference.scope !== scope) {
    setReference({
      file: referenceFile, version: reference.version + 1,
      scope, confirmed: {},
    })
  }
  const { file, version, matches, confirmed } = reference
  const comparisonEnabled = Boolean(comparisonScope && file)
  const predictionModels = [...new Set(
    displayPredictions
      .filter((prediction) => prediction.provenance === 'model')
      .map((prediction) => prediction.model),
  )]
  const shouldMatch = referenceReady && passages.length > 0
  useEffect(() => {
    if (!shouldMatch || !comparisonScope || !file) return
    const controller = new AbortController()
    void matchDocumentReference(comparisonScope, file, controller.signal)
      .catch(() => null)
      .then((results) => {
        if (controller.signal.aborted) return
        setReference((current) => current.version === version
          ? { ...current, matches: results }
          : current)
      })
    return () => controller.abort()
  }, [comparisonScope, file, shouldMatch, version])

  function comparison(passage: Passage | null, prediction: Prediction | null) {
    if (!comparisonEnabled || !passage) return undefined
    const { id } = passage
    const match = matches?.[id]
    const referenceStatus = matches === undefined ? 'Matching…'
      : matches === null ? 'Unavailable'
      : match?.status === 'still_redacted' ? 'Still Redacted'
      : match?.status === 'model_candidate' ? 'Astra transcription'
      : match?.status === 'partial' ? 'Partly Revealed'
      : !match || match.status === 'needs_review' ? 'Needs Review'
      : undefined
    return (
      <ComparisonResult
        key={id + ':' + version}
        prediction={prediction?.text}
        predictionStatus={missingPredictionMessage}
        predictionBasis={prediction ? predictionProvenanceLabel(prediction) : undefined}
        onOpenPrediction={prediction ? () => onSelectPassage(id) : undefined}
        reference={confirmed[id]}
        candidate={match?.text ?? undefined}
        referenceStatus={referenceStatus}
        onVerify={match && match.status !== 'still_redacted'
          ? (text) => setReference((current) => current.version === version
            ? { ...current, confirmed: { ...current.confirmed, [id]: text } }
            : current)
          : undefined}
        split={split}
        onResize={setSplit}
      />
    )
  }

  return (
    <aside className="prediction-sidebar" aria-label="Passage predictions">
      <div className="sidebar-scroll">
        <SelectedPassage
          passage={activePassage}
          prediction={activePrediction}
          onOpenPrediction={activeJob && activePrediction
            ? () => onSelectPassage(activePrediction.passageId)
            : undefined}
          onDismiss={onDismissSelection}
          missingPredictionMessage={missingPredictionMessage}
          comparison={comparison(activePassage, activePrediction)}
          evaluation={comparisonEnabled && (
            <PassageEvaluation
              jobId={activePrediction?.predictionBasis === 'model_only_v1' ? undefined : activeJob}
              reference={activePassage ? confirmed[activePassage.id] : undefined}
              referenceVersion={version}
            />
          )}
        />

        <div className="prediction-list-heading">
          <div>
            <h2>Predictions</h2>
            {predictionModels.length > 0 ? (
              <p className="prediction-model-name">
                {predictionModels.map((model, index) => (
                  <Fragment key={model}>
                    <span>{model}</span>
                    {index < predictionModels.length - 1 ? ', ' : null}
                  </Fragment>
                ))}
              </p>
            ) : null}
          </div>
          {(phase === 'predicting' || phase === 'partial') ? (
            <p className="processing-label" role="status"><span aria-hidden="true" />Predicting hidden passages…</p>
          ) : null}
        </div>
        {onReferenceChange && <GroundTruthUpload file={referenceFile} onFileChange={onReferenceChange} />}

        {error ? <p className="sidebar-state is-error" role="alert">{error}</p> : null}
        {phase === 'empty' && displayPredictions.length === 0 && !error ? (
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
                comparison={comparison(passage, prediction)}
                onSelect={onSelectPassage}
              />
            ) : null
          })}
        </div>
      </div>
    </aside>
  )
}

function savedJobId(prediction: Prediction | null) {
  return prediction?.provenance === 'model' ? prediction.jobId : undefined
}
