import type { DocumentDescriptor, Prediction, PredictionBasis } from '../types'

export class PredictionStreamError extends Error {
  readonly retryable: boolean
  readonly failedPassageIds: readonly string[]

  constructor(
    message: string,
    options: {
      retryable?: boolean
      failedPassageIds?: readonly string[]
      cause?: unknown
    } = {},
  ) {
    super(message, { cause: options.cause })
    this.name = 'PredictionStreamError'
    this.retryable = options.retryable ?? true
    this.failedPassageIds = options.failedPassageIds ?? []
  }
}

export interface PredictionService {
  stream(
    document: DocumentDescriptor,
    signal: AbortSignal,
    onPrediction: (prediction: Prediction) => void,
    options?: {
      jobBases?: Readonly<Record<string, PredictionBasis>>
      jobPassages?: Readonly<Record<string, string>>
      jobRevisions?: Readonly<Record<string, number>>
    },
  ): Promise<void>
}
