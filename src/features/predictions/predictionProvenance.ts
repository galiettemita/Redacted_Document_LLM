import type { Prediction } from '../../types'

export function predictionProvenanceLabel(prediction: Prediction): string | null {
  if (prediction.provenance === 'simulated') return 'Simulated prediction'
  return prediction.predictionBasis === 'model_only_v1'
    ? 'Model-only prediction — no archive evidence used'
    : null
}
