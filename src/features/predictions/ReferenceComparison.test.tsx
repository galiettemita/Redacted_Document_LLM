import { fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { PredictionSidebar } from './PredictionSidebar'
import { ComparisonResult } from './ReferenceComparison'

const prediction = {
  jobId: 'saved-job',
  passageId: 'passage-7',
  page: 1,
  model: 'GPT-6 Astra',
  text: '21 PM 4:36',
  provenance: 'model',
  predictionBasis: 'best_available_foiarchive_bm25_v1',
} as const

const sidebar: React.ComponentProps<typeof PredictionSidebar> = {
  passages: [
    { id: 'passage-7', label: 'Passage 7', page: 1, rects: [] },
    { id: 'passage-8', label: 'Passage 8', page: 2, rects: [] },
  ],
  predictions: [prediction, { ...prediction, jobId: 'other-job', passageId: 'passage-8', page: 2, text: '1801 and 1829' }],
  phase: 'complete',
  error: null,
  activePassageId: 'passage-7',
  onSelectPassage: vi.fn(),
  onDismissSelection: vi.fn(),
  comparisonScope: 'uploaded-document',
}

function renderSidebar() {
  return render(<PredictionSidebar {...sidebar} />)
}

function attach(name: string) {
  fireEvent.change(screen.getByLabelText('Reference PDF'), {
    target: { files: [new File(['sample'], name, { type: 'application/pdf' })] },
  })
}

afterEach(() => vi.unstubAllGlobals())

describe('ground-truth comparison', () => {
  it('opens the matching redaction when the prediction text in a saved row is clicked', () => {
    const onSelectPassage = vi.fn()
    render(<PredictionSidebar {...sidebar} onSelectPassage={onSelectPassage} />)
    const row = within(screen.getByRole('article'))

    fireEvent.click(row.getByRole('button', { name: 'Ground Truth' }))
    fireEvent.keyDown(row.getByRole('separator'), { key: 'ArrowRight' })
    expect(onSelectPassage).not.toHaveBeenCalled()

    fireEvent.click(row.getByText('1801 and 1829'))
    expect(onSelectPassage).toHaveBeenCalledExactlyOnceWith('passage-8')
  })

  it('opens the redaction from the already selected prediction', () => {
    const onSelectPassage = vi.fn()
    render(<PredictionSidebar {...sidebar} onSelectPassage={onSelectPassage} />)
    const selected = within(screen.getByRole('region', { name: 'Selected passage' }))

    fireEvent.click(selected.getByText('21 PM 4:36'))

    expect(onSelectPassage).toHaveBeenCalledExactlyOnceWith('passage-7')
  })

  it('marks shared phrases, additions and omissions in place without changing either text', () => {
    render(<ComparisonResult prediction="1801 and 1829 PM 4:36" reference="1812 and 1829 today" />)
    const predictionCell = screen.getByRole('region', { name: 'Prediction' })
    const referenceCell = screen.getByRole('region', { name: 'Ground Truth' })
    expect(predictionCell).toHaveTextContent('1801 and 1829 PM 4:36')
    expect(referenceCell).toHaveTextContent('1812 and 1829 today')
    for (const cell of [predictionCell, referenceCell]) {
      expect(within(cell).getByText('and 1829')).toHaveClass('comparison-shared')
    }
    expect(within(predictionCell).getByText('PM 4:36')).toHaveClass('comparison-added')
    expect(within(referenceCell).getByText('1812')).toHaveClass('comparison-missing')
    expect(within(referenceCell).getByText('today')).toHaveClass('comparison-missing')
    expect(screen.queryByText('Extra Text')).not.toBeInTheDocument()
  })

  it('leaves the wording unmarked when the reference still withholds words', () => {
    const { container } = render(<ComparisonResult prediction="21 PM 4:36" reference="21 [STILL REDACTED]" />)
    expect(screen.getByRole('region', { name: 'Ground Truth' })).toHaveTextContent('21 [STILL REDACTED]')
    expect(container.querySelector('mark, .comparison-added')).toBeNull()
  })

  it('resizes the selected passage and saved rows together using the divider', () => {
    renderSidebar()
    const dividers = screen.getAllByRole('separator', { name: 'Resize comparison' })
    expect(dividers).toHaveLength(2)
    fireEvent.keyDown(dividers[0], { key: 'ArrowRight' })
    expect(dividers[1]).toHaveAttribute('aria-valuenow', '55')
    expect(dividers[1].parentElement?.style.getPropertyValue('--comparison-left')).toBe('55%')
    fireEvent.keyDown(dividers[1], { key: 'Home' })
    expect(dividers[0]).toHaveAttribute('aria-valuenow', '20')
  })

  it('matches saved rows on attachment and compares an inline correction only after confirmation', async () => {
    vi.stubGlobal('fetch', async (url: string) => Response.json({
      status: 'candidate', page: 1, text: url.includes('other-job') ? '1812 and 1829' : 'Z 1',
    }))
    const { rerender } = renderSidebar()
    attach('reference.pdf')
    const candidate = await screen.findByRole('button', { name: 'Verify Ground Truth: Z 1' })
    expect(await screen.findByRole('button', { name: 'Verify Ground Truth: 1812 and 1829' })).toBeInTheDocument()
    expect(screen.queryByText('PM 4:36')).not.toBeInTheDocument()
    fireEvent.click(candidate)
    const cell = screen.getByRole('textbox', { name: 'Ground Truth' })
    fireEvent.change(cell, { target: { value: '21' } })
    fireEvent.keyDown(cell, { key: 'Enter' })
    expect(screen.getByText('PM 4:36')).toHaveClass('comparison-added')
    rerender(<PredictionSidebar {...sidebar} activePassageId="passage-8" />)
    expect(screen.getByText('PM 4:36')).toHaveClass('comparison-added')
    attach('replacement.pdf')
    expect(screen.queryByText('PM 4:36')).not.toBeInTheDocument()
    expect(await screen.findByRole('button', { name: 'Verify Ground Truth: Z 1' })).toBeInTheDocument()
  })
})
