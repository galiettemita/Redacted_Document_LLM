import { Fragment, useEffect, useRef, useState } from 'react'
import { matchPredictionReference } from '../../services/backendApi'
import type { ReferenceMatch } from '../../services/backendApi'
import type { Passage, Prediction, PredictionPhase } from '../../types'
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
}: PredictionSidebarProps) {
  const input = useRef<HTMLInputElement>(null)
  const [split, setSplit] = useState(50)
  const [reference, setReference] = useState<{ file: File, firstJob?: string }>()
  const [matches, setMatches] = useState<Record<string, ReferenceMatch | null>>({})
  const [confirmed, setConfirmed] = useState<Record<string, string>>({})
  const [referenceVersion, setReferenceVersion] = useState(0)
  const displayPredictions = orderedPredictionsForPassages(passages, predictions)
  const activePassage = passages.find((passage) => passage.id === activePassageId) ?? null
  const activePrediction = displayPredictions.find(
    (prediction) => prediction.passageId === activePassageId,
  ) ?? null
  const visiblePredictions = displayPredictions.filter(
    (prediction) => prediction.passageId !== activePassageId,
  )
  const activeJob = savedJobId(activePrediction)
  const predictionModels = [...new Set(
    displayPredictions
      .filter((prediction) => prediction.provenance === 'model')
      .map((prediction) => prediction.model),
  )]
  const jobs = comparisonScope ? displayPredictions.flatMap((prediction) => savedJobId(prediction) ?? []) : []
  const firstJob = reference?.firstJob
  const nextJob = firstJob && jobs.includes(firstJob) && !Object.hasOwn(matches, firstJob)
    ? firstJob
    : jobs.find((job) => !Object.hasOwn(matches, job))

  useEffect(() => {
    if (!nextJob || !reference) return
    const controller = new AbortController()
    void matchPredictionReference(nextJob, reference.file, controller.signal)
      .catch(() => null)
      .then((match) => {
        if (!controller.signal.aborted) setMatches((items) => ({ ...items, [nextJob]: match }))
      })
    return () => controller.abort()
  }, [nextJob, reference])

  function comparison(prediction: Prediction | null) {
    const job = savedJobId(prediction)
    if (!comparisonScope || !prediction || !job) return undefined
    const match = matches[job]
    const referenceStatus = !reference ? 'Attach reference PDF'
      : match === null ? 'Reference unavailable · Enter verified text'
      : match?.status === 'needs_review' ? 'No reliable match · Enter verified text'
      : match?.status === 'still_redacted' ? 'Still redacted'
      : undefined
    return (
      <ComparisonResult
        key={job + ':' + referenceVersion}
        prediction={prediction.text}
        predictionBasis={predictionProvenanceLabel(prediction)}
        onOpenPrediction={() => onSelectPassage(prediction.passageId)}
        reference={confirmed[job]}
        candidate={match?.status === 'candidate' ? match.text ?? undefined : undefined}
        referenceStatus={referenceStatus}
        onChooseFile={() => input.current?.click()}
        onVerify={reference ? (text) => setConfirmed((items) => ({ ...items, [job]: text })) : undefined}
        split={split}
        onResize={setSplit}
      />
    )
  }

  return (
    <aside className="prediction-sidebar" aria-label="Passage predictions">
      {comparisonScope && (
        <input
          ref={input}
          type="file"
          hidden
          aria-label="Reference PDF"
          accept=".pdf,application/pdf"
          onChange={(event) => {
            const file = event.currentTarget.files?.[0]
            if (!file) return
            setReference({ file, firstJob: activeJob })
            setMatches({})
            setConfirmed({})
            setReferenceVersion((version) => version + 1)
            event.currentTarget.value = ''
          }}
        />
      )}
      <div className="sidebar-scroll">
        <SelectedPassage
          passage={activePassage}
          prediction={activePrediction}
          onDismiss={onDismissSelection}
          missingPredictionMessage={missingPredictionMessage}
          comparison={comparison(activePrediction)}
          evaluation={comparisonScope && (
            <PassageEvaluation
              jobId={activePrediction?.predictionBasis === 'model_only_v1' ? undefined : activeJob}
              reference={activeJob ? confirmed[activeJob] : undefined}
              referenceVersion={referenceVersion}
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
