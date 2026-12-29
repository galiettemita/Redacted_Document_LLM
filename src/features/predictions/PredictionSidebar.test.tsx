import { fireEvent, render, screen } from '@testing-library/react'
import { TEST_PASSAGES, TEST_PREDICTIONS } from '../../test/fixtures'
import type { PredictionBasis } from '../../types'
import '../../styles/global.css'
import { PredictionSidebar } from './PredictionSidebar'

describe('PredictionSidebar', () => {
  it('shows the active passage once and keeps the remaining cards in document order', () => {
    const { container } = render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={TEST_PREDICTIONS.slice(0, 3)}
        phase="partial"
        error={null}
        activePassageId="passage-2"
        onSelectPassage={vi.fn()}
        onDismissSelection={vi.fn()}
      />,
    )

    expect(screen.getByRole('heading', { name: 'Selected passage' })).toBeInTheDocument()
    expect(screen.getAllByText('Passage 2')).toHaveLength(1)
    const cards = screen.getAllByRole('button', { name: /Open Passage/ })
    expect(cards.map((card) => card.getAttribute('aria-label'))).toEqual([
      'Open Passage 1 on page 1',
      'Open Passage 3 on page 2',
    ])
    expect(screen.getByText('Predicting hidden passages…')).toBeInTheDocument()
    expect(screen.getAllByText('GPT-6 Astra')).toHaveLength(1)
    expect(container.querySelector('.prediction-model-name')).toHaveTextContent('GPT-6 Astra')
  })

  it('uses passage order when prediction events arrive out of order', () => {
    render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={[...TEST_PREDICTIONS].reverse()}
        phase="complete"
        error={null}
        activePassageId={null}
        onSelectPassage={vi.fn()}
        onDismissSelection={vi.fn()}
      />,
    )

    expect(screen.getAllByRole('button', { name: /Open Passage/ }).map(
      (card) => card.getAttribute('aria-label'),
    )).toEqual([
      'Open Passage 1 on page 1',
      'Open Passage 2 on page 1',
      'Open Passage 3 on page 2',
    ])
  })

  it('does not show an empty-state contradiction beside retained predictions', () => {
    render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={TEST_PREDICTIONS.slice(0, 1)}
        phase="empty"
        error={null}
        activePassageId={null}
        onSelectPassage={vi.fn()}
        onDismissSelection={vi.fn()}
      />,
    )

    expect(screen.getByText(TEST_PREDICTIONS[0].text)).toBeInTheDocument()
    expect(screen.queryByText(
      'No model predictions are available for this document.',
    )).not.toBeInTheDocument()
  })

  it('ignores predictions for passages that are no longer in the document', () => {
    const stalePrediction = {
      ...TEST_PREDICTIONS[0],
      passageId: 'removed-passage',
      model: 'Stale model name',
    }
    const { container } = render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={[stalePrediction]}
        phase="empty"
        error={null}
        activePassageId={null}
        onSelectPassage={vi.fn()}
        onDismissSelection={vi.fn()}
      />,
    )

    expect(screen.queryByText(stalePrediction.text)).not.toBeInTheDocument()
    expect(screen.queryByText('Stale model name')).not.toBeInTheDocument()
    expect(container.querySelectorAll('.prediction-card')).toHaveLength(0)
    expect(screen.getByText(
      'No model predictions are available for this document.',
    )).toBeInTheDocument()
  })

  it('preserves prediction paragraphs and wraps unbroken model output', () => {
    const text = `First paragraph.\n\n${'x'.repeat(500)}`
    const { container } = render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={[{ ...TEST_PREDICTIONS[0], text }]}
        phase="complete"
        error={null}
        activePassageId={null}
        onSelectPassage={vi.fn()}
        onDismissSelection={vi.fn()}
      />,
    )

    const output = container.querySelector('.prediction-text')
    expect(output).toHaveTextContent('First paragraph.')
    expect(output?.textContent).toBe(text)
    expect(output).toHaveStyle({
      overflowWrap: 'anywhere',
      whiteSpace: 'pre-wrap',
    })
  })

  it('uses current passage metadata instead of stale event page metadata', () => {
    render(
      <PredictionSidebar
        passages={[{ ...TEST_PASSAGES[0], page: 7 }]}
        predictions={[{ ...TEST_PREDICTIONS[0], page: 1 }]}
        phase="complete"
        error={null}
        activePassageId={null}
        onSelectPassage={vi.fn()}
        onDismissSelection={vi.fn()}
      />,
    )

    expect(screen.getByRole('button', {
      name: 'Open Passage 1 on page 7',
    })).toHaveTextContent('Page 7')
    expect(screen.queryByText('Page 1')).not.toBeInTheDocument()
  })

  it('keeps completed cards visible when a later stream error is shown', () => {
    render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={TEST_PREDICTIONS.slice(0, 1)}
        phase="failed"
        error="The later prediction could not be completed."
        activePassageId={null}
        onSelectPassage={vi.fn()}
        onDismissSelection={vi.fn()}
      />,
    )

    expect(screen.getByRole('alert')).toHaveTextContent(
      'The later prediction could not be completed.',
    )
    expect(screen.getByText(TEST_PREDICTIONS[0].text)).toBeInTheDocument()
  })

  it('navigates only when a card is activated, not when it is hovered', () => {
    const onSelectPassage = vi.fn()
    render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={TEST_PREDICTIONS.slice(0, 2)}
        phase="complete"
        error={null}
        activePassageId={null}
        onSelectPassage={onSelectPassage}
        onDismissSelection={vi.fn()}
      />,
    )

    const firstCard = screen.getByRole('button', { name: 'Open Passage 1 on page 1' })
    fireEvent.mouseEnter(firstCard)
    expect(onSelectPassage).not.toHaveBeenCalled()
    fireEvent.click(firstCard)
    expect(onSelectPassage).toHaveBeenCalledWith('passage-1')
  })

  it('offers a clear selection action from the dedicated selected area', () => {
    const onDismissSelection = vi.fn()
    render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={TEST_PREDICTIONS.slice(0, 1)}
        phase="complete"
        error={null}
        activePassageId="passage-1"
        onSelectPassage={vi.fn()}
        onDismissSelection={onDismissSelection}
      />,
    )

    fireEvent.click(screen.getByRole('button', { name: 'Dismiss selected passage' }))
    expect(onDismissSelection).toHaveBeenCalledOnce()
  })

  it('shows the provider model once without exposing token or cost metadata', () => {
    render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={TEST_PREDICTIONS.slice(0, 2).map((prediction) => ({
          ...prediction,
          model: 'GPT-6 Astra',
          provenance: 'model' as const,
          predictionBasis: 'model_only_v1' as const,
          usage: {
            inputTokens: 2_000,
            outputTokens: 120,
            totalTokens: 2_120,
            reasoningTokens: 30,
            estimatedCostUsd: 0.026,
            pricingVersion: '2026-11-13',
          },
        }))}
        phase="complete"
        error={null}
        activePassageId="passage-1"
        onSelectPassage={vi.fn()}
        onDismissSelection={vi.fn()}
      />,
    )

    expect(screen.getAllByText(
      'Model-only prediction — no archive evidence used',
    )).toHaveLength(2)
    expect(screen.getAllByText('GPT-6 Astra')).toHaveLength(1)
    expect(screen.queryByText(/2,120 tokens/i)).not.toBeInTheDocument()
    expect(screen.queryByText(/\$0\.0260 estimated/i)).not.toBeInTheDocument()
    expect(screen.queryByText('Simulated prediction')).not.toBeInTheDocument()
  })

  it('labels invented output as simulated and never as a model result', () => {
    const { container } = render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={[{
          passageId: TEST_PREDICTIONS[0].passageId,
          page: TEST_PREDICTIONS[0].page,
          model: 'Demo LLM',
          text: TEST_PREDICTIONS[0].text,
          provenance: 'simulated',
        }]}
        phase="complete"
        error={null}
        activePassageId="passage-1"
        onSelectPassage={vi.fn()}
        onDismissSelection={vi.fn()}
      />,
    )

    expect(screen.getByText('Simulated prediction')).toBeInTheDocument()
    expect(screen.queryByText('Demo LLM')).not.toBeInTheDocument()
    expect(container.querySelector('.prediction-model-name')).not.toBeInTheDocument()
    expect(screen.queryByText(
      'Model-only prediction — no archive evidence used',
    )).not.toBeInTheDocument()
  })

  it('does not show a model name before a real prediction exists', () => {
    const { container } = render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={[]}
        phase="idle"
        error={null}
        activePassageId={null}
        onSelectPassage={vi.fn()}
        onDismissSelection={vi.fn()}
      />,
    )

    expect(screen.getByRole('heading', { name: 'Predictions' })).toBeInTheDocument()
    expect(container.querySelector('.prediction-model-name')).not.toBeInTheDocument()
  })

  it('shows staged predictions without any provenance or implementation label', () => {
    const staged = TEST_PREDICTIONS.slice(0, 2).map((prediction) => ({
      ...prediction,
      provenance: 'model' as const,
      predictionBasis: 'best_available_foiarchive_bm25_v1' as const,
    }))

    const { container } = render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={staged}
        phase="complete"
        error={null}
        activePassageId="passage-1"
        onSelectPassage={vi.fn()}
        onDismissSelection={vi.fn()}
      />,
    )

    expect(screen.getByText(staged[0].text)).toBeInTheDocument()
    expect(screen.getByText(staged[1].text)).toBeInTheDocument()
    expect(container.querySelectorAll('.prediction-provenance')).toHaveLength(0)
    expect(container).not.toHaveTextContent(/BM25|dense|staged|Andrew|method|archive-assisted/i)
  })

  it.each<PredictionBasis>([
    'best_available_foiarchive_v1',
    'paper_exact_v1',
  ])('shows %s results without research method labels', (predictionBasis) => {
    const { container } = render(
      <PredictionSidebar
        passages={TEST_PASSAGES}
        predictions={[{
          passageId: TEST_PREDICTIONS[0].passageId,
          page: TEST_PREDICTIONS[0].page,
          model: 'GPT-6 Astra',
          text: TEST_PREDICTIONS[0].text,
          provenance: 'model',
          predictionBasis,
        }]}
        phase="complete"
        error={null}
        activePassageId={null}
        onSelectPassage={vi.fn()}
        onDismissSelection={vi.fn()}
      />,
    )

    expect(screen.getByText(TEST_PREDICTIONS[0].text)).toBeInTheDocument()
    expect(container.querySelectorAll('.prediction-provenance')).toHaveLength(0)
    expect(container).not.toHaveTextContent(/RAG|archive-assisted|paper-method/i)
  })
})
