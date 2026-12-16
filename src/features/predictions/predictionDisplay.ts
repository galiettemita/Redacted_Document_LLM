import type { Passage, Prediction } from '../../types'

export function orderedPredictionsForPassages(
  passages: readonly Passage[],
  predictions: readonly Prediction[],
): Prediction[] {
  const latestPredictionByPassage = new Map<string, Prediction>()
  for (const prediction of predictions) {
    latestPredictionByPassage.set(prediction.passageId, prediction)
  }

  return passages.flatMap((passage) => {
    const prediction = latestPredictionByPassage.get(passage.id)
    return prediction ? [prediction] : []
  })
}
