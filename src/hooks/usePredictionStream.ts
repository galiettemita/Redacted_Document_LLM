import { useEffect, useState } from 'react'
import type { PredictionService } from '../services/predictionService'
import { PredictionStreamError } from '../services/predictionService'
import type {
  DocumentDescriptor,
  Prediction,
  PredictionBasis,
  PredictionPhase,
} from '../types'

const EMPTY_JOB_BASES: Readonly<Record<string, PredictionBasis>> = {}
const EMPTY_JOB_PASSAGES: Readonly<Record<string, string>> = {}
const EMPTY_JOB_REVISIONS: Readonly<Record<string, number>> = {}

export function usePredictionStream(
  document: DocumentDescriptor | null,
  service: PredictionService,
  runKey: number,
  jobBases: Readonly<Record<string, PredictionBasis>> = EMPTY_JOB_BASES,
  jobPassages: Readonly<Record<string, string>> = EMPTY_JOB_PASSAGES,
  jobRevisions: Readonly<Record<string, number>> = EMPTY_JOB_REVISIONS,
) {
  const [predictions, setPredictions] = useState<Prediction[]>([])
  const [phase, setPhase] = useState<PredictionPhase>('idle')
  const [phaseRunKey, setPhaseRunKey] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [retryable, setRetryable] = useState(true)
  const [failedPassageIds, setFailedPassageIds] = useState<readonly string[]>([])

  useEffect(() => {
    if (!document || runKey < 1) {
      setPredictions([])
      setPhase('idle')
      setPhaseRunKey(0)
      setError(null)
      setRetryable(true)
      setFailedPassageIds([])
      return
    }
    const controller = new AbortController()
    let completedCount = 0
    setPhaseRunKey(runKey)
    setPhase('predicting')
    setError(null)
    setRetryable(true)
    setFailedPassageIds([])

    void service.stream(document, controller.signal, (prediction) => {
      if (controller.signal.aborted) return
      completedCount += 1
      setPredictions((current) => {
        const existing = current.findIndex(
          (item) => item.passageId === prediction.passageId,
        )
        if (existing < 0) return [...current, prediction]
        return current.map((item, index) => (
          index === existing ? prediction : item
        ))
      })
      setPhase('partial')
    }, { jobBases, jobPassages, jobRevisions }).then(() => {
      if (controller.signal.aborted) return
      setPhase(completedCount > 0 ? 'complete' : 'empty')
    }).catch((reason: unknown) => {
      if (controller.signal.aborted) return
      setError(reason instanceof Error ? reason.message : 'Predictions are unavailable.')
      setRetryable(!(reason instanceof PredictionStreamError) || reason.retryable)
      setFailedPassageIds(
        reason instanceof PredictionStreamError ? reason.failedPassageIds : [],
      )
      setPhase('failed')
    })

    return () => controller.abort()
  }, [document, jobBases, jobPassages, jobRevisions, runKey, service])

  return { predictions, phase, phaseRunKey, error, retryable, failedPassageIds }
}
