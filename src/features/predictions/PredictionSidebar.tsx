import { Fragment, useEffect, useState } from 'react'
import { matchPredictionReference } from '../../services/backendApi'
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
  referenceFile?: File | null
  onReferenceChange?: (file: File | null) => void
}

interface ReferenceState {
  file: File | null
  version: number
  firstJob?: string
  matches: Record<string, ReferenceMatch | null>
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
  referenceFile = null,
  onReferenceChange,
}: PredictionSidebarProps) {
  const [split, setSplit] = useState(50)
  const [reference, setReference] = useState<ReferenceState>({
    file: referenceFile, version: 0, matches: {}, confirmed: {},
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
  if (reference.file !== referenceFile) {
    setReference({
      file: referenceFile, version: reference.version + 1,
      firstJob: activeJob, matches: {}, confirmed: {},
    })
  }
  const { file, version, firstJob, matches, confirmed } = reference
  const comparisonEnabled = Boolean(comparisonScope && file)
  const predictionModels = [...new Set(
    displayPredictions
      .filter((prediction) => prediction.provenance === 'model')
      .map((prediction) => prediction.model),
  )]
  const jobs = comparisonEnabled ? displayPredictions.flatMap((prediction) => savedJobId(prediction) ?? []) : []
  const nextJob = firstJob && jobs.includes(firstJob) && !Object.hasOwn(matches, firstJob)
    ? firstJob
    : jobs.find((job) => !Object.hasOwn(matches, job))

  useEffect(() => {
    if (!nextJob || !file) return
    const controller = new AbortController()
    void matchPredictionReference(nextJob, file, controller.signal)
      .catch(() => null)
      .then((match) => {
        if (controller.signal.aborted) return
        setReference((current) => current.version === version
          ? { ...current, matches: { ...current.matches, [nextJob]: match } }
          : current)
      })
    return () => controller.abort()
  }, [nextJob, file, version])

  function comparison(prediction: Prediction | null) {
    const job = savedJobId(prediction)
    if (!comparisonEnabled || !prediction || !job) return undefined
    const match = matches[job]
    const referenceStatus = match === null ? 'Reference unavailable · Enter verified text'
      : match?.status === 'needs_review' ? 'No reliable match · Enter verified text'
      : match?.status === 'still_redacted' ? 'Still redacted'
      : undefined
    return (
      <ComparisonResult
        key={job + ':' + version}
        prediction={prediction.text}
        predictionBasis={predictionProvenanceLabel(prediction)}
        onOpenPrediction={() => onSelectPassage(prediction.passageId)}
        reference={confirmed[job]}
        candidate={match?.status === 'candidate' ? match.text ?? undefined : undefined}
        referenceStatus={referenceStatus}
        onVerify={(text) => setReference((current) => current.version === version
          ? { ...current, confirmed: { ...current.confirmed, [job]: text } }
          : current)}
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
          comparison={comparison(activePrediction)}
          evaluation={comparisonEnabled && (
            <PassageEvaluation
              jobId={activePrediction?.predictionBasis === 'model_only_v1' ? undefined : activeJob}
              reference={activeJob ? confirmed[activeJob] : undefined}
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
                comparison={comparison(prediction)}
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
