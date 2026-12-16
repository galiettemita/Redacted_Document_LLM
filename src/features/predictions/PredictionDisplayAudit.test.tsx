import { render, screen } from '@testing-library/react'
import { TEST_PASSAGES, TEST_PREDICTIONS } from '../../test/fixtures'
import { PredictionSidebar } from './PredictionSidebar'

describe('prediction display audit findings', () => {
  it.fails('keeps every result attributable when one document contains multiple models', () => {
    render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={[
          { ...TEST_PREDICTIONS[0], model: 'Model A' },
          { ...TEST_PREDICTIONS[1], model: 'Model B' },
        ]}
        phase="complete"
        error={null}
        activePassageId={null}
        onSelectPassage={vi.fn()}
        onDismissSelection={vi.fn()}
      />,
    )

    expect(screen.getByText('Model A')).toBeInTheDocument()
    expect(screen.getByText('Model B')).toBeInTheDocument()
  })

  it.fails('does not announce an empty result when an error explains the outcome', () => {
    render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={[]}
        phase="empty"
        error="The prediction stream was unavailable."
        activePassageId={null}
        onSelectPassage={vi.fn()}
        onDismissSelection={vi.fn()}
      />,
    )

    expect(screen.getByRole('alert')).toBeInTheDocument()
    expect(screen.queryByText(
      'No model predictions are available for this document.',
    )).not.toBeInTheDocument()
  })

  it.fails('announces progressive prediction status to assistive technology', () => {
    render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={TEST_PREDICTIONS.slice(0, 1)}
        phase="partial"
        error={null}
        activePassageId={null}
        onSelectPassage={vi.fn()}
        onDismissSelection={vi.fn()}
      />,
    )

    expect(screen.getByRole('status')).toHaveTextContent(
      'Predicting hidden passages…',
    )
  })
})
