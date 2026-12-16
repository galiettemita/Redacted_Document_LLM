import { TEST_PASSAGES, TEST_PREDICTIONS } from '../../test/fixtures'
import { orderedPredictionsForPassages } from './predictionDisplay'

describe('orderedPredictionsForPassages', () => {
  it('returns only current-passage predictions in stable document order', () => {
    const stalePrediction = {
      ...TEST_PREDICTIONS[0],
      passageId: 'removed-passage',
      text: 'Stale result',
    }

    expect(orderedPredictionsForPassages(
      TEST_PASSAGES,
      [stalePrediction, ...[...TEST_PREDICTIONS].reverse()],
    ).map((prediction) => prediction.passageId)).toEqual([
      'passage-1',
      'passage-2',
      'passage-3',
    ])
  })

  it('uses the latest event if duplicate passage results reach the display boundary', () => {
    const replayedPrediction = {
      ...TEST_PREDICTIONS[0],
      text: 'Latest replayed result',
    }

    expect(orderedPredictionsForPassages(
      TEST_PASSAGES,
      [TEST_PREDICTIONS[0], replayedPrediction],
    )).toEqual([replayedPrediction])
  })
})
