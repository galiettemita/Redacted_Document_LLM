import { act, fireEvent, render, screen, within } from '@testing-library/react'
import { useState } from 'react'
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
  return render(<SidebarWithUpload />)
}

function SidebarWithUpload({ activePassageId = 'passage-7', onSelectPassage = sidebar.onSelectPassage } = {}) {
  const [file, setFile] = useState<File | null>(null)
  return (
    <PredictionSidebar
      {...sidebar}
      activePassageId={activePassageId}
      onSelectPassage={onSelectPassage}
      referenceFile={file}
      onReferenceChange={setFile}
    />
  )
}

function attach(name: string) {
  fireEvent.change(screen.getByLabelText('Ground Truth PDF'), {
    target: { files: [new File(['sample'], name, { type: 'application/pdf' })] },
  })
}

afterEach(() => vi.unstubAllGlobals())

describe('ground-truth comparison', () => {
  it('offers a reference upload while hiding comparison controls for a document without one', () => {
    renderSidebar()

    expect(screen.getByRole('button', { name: 'Upload Ground Truth' })).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'Ground Truth' })).not.toBeInTheDocument()
    expect(screen.queryByRole('separator')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Evaluate' })).not.toBeInTheDocument()
  })

  it('opens the matching redaction when the prediction text in a plain row is clicked', () => {
    const onSelectPassage = vi.fn()
    render(<SidebarWithUpload onSelectPassage={onSelectPassage} />)

    fireEvent.click(screen.getByText('1801 and 1829'))
    expect(onSelectPassage).toHaveBeenCalledExactlyOnceWith('passage-8')
  })

  it('opens the redaction from the already selected prediction', () => {
    const onSelectPassage = vi.fn()
    render(<SidebarWithUpload onSelectPassage={onSelectPassage} />)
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

  it('resizes the selected passage and saved rows together after attaching a reference', async () => {
    const onSelectPassage = vi.fn()
    vi.stubGlobal('fetch', async () => Response.json({
      'passage-7': { status: 'needs_review', page: 1, text: null, revision: 1 },
      'passage-8': { status: 'needs_review', page: 2, text: null, revision: 1 },
    }))
    render(<SidebarWithUpload onSelectPassage={onSelectPassage} />)
    attach('reference.pdf')
    await screen.findAllByText('Needs Review')
    const dividers = screen.getAllByRole('separator', { name: 'Resize comparison' })
    expect(dividers).toHaveLength(2)
    fireEvent.keyDown(dividers[0], { key: 'ArrowRight' })
    expect(dividers[1]).toHaveAttribute('aria-valuenow', '55')
    expect(dividers[1].parentElement?.style.getPropertyValue('--comparison-left')).toBe('55%')
    fireEvent.keyDown(dividers[1], { key: 'Home' })
    expect(dividers[0]).toHaveAttribute('aria-valuenow', '20')
    expect(onSelectPassage).not.toHaveBeenCalled()
    fireEvent.click(within(screen.getByRole('article')).getByText('1801 and 1829'))
    expect(onSelectPassage).toHaveBeenCalledExactlyOnceWith('passage-8')
  })

  it('matches saved rows on attachment and compares an inline correction only after confirmation', async () => {
    const match = vi.fn(async () => Response.json({
      'passage-7': { status: 'candidate', page: 1, text: 'Z 1', revision: 1 },
      'passage-8': { status: 'candidate', page: 2, text: '1812 and 1829', revision: 1 },
    }))
    vi.stubGlobal('fetch', match)
    const { rerender } = renderSidebar()
    attach('reference.pdf')
    const candidate = await screen.findByRole('button', { name: 'Verify Ground Truth: Z 1' })
    expect(await screen.findByRole('button', { name: 'Verify Ground Truth: 1812 and 1829' })).toBeInTheDocument()
    expect(match).toHaveBeenCalledTimes(1)
    expect(screen.queryByText('PM 4:36')).not.toBeInTheDocument()
    fireEvent.click(candidate)
    const cell = screen.getByRole('textbox', { name: 'Ground Truth' })
    fireEvent.change(cell, { target: { value: '21' } })
    fireEvent.keyDown(cell, { key: 'Enter' })
    expect(screen.getByText('PM 4:36')).toHaveClass('comparison-added')
    rerender(<SidebarWithUpload activePassageId="passage-8" />)
    expect(screen.getByText('PM 4:36')).toHaveClass('comparison-added')
    attach('replacement.pdf')
    expect(screen.queryByText('PM 4:36')).not.toBeInTheDocument()
    expect(await screen.findByRole('button', { name: 'Verify Ground Truth: Z 1' })).toBeInTheDocument()
  })

  it('labels a model transcription and requires verification before evaluation', async () => {
    vi.stubGlobal('fetch', async () => Response.json({
      'passage-7': { status: 'model_candidate', page: 1, text: '742', revision: 1 },
    }))
    renderSidebar()
    attach('archive-copy.pdf')
    expect(await screen.findByText('Astra transcription')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Verify Ground Truth: 742' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Evaluate' })).not.toBeInTheDocument()
  })

  it('reads a selected passage before predictions run', async () => {
    const match = vi.fn(async () => Response.json({
      'passage-7': { status: 'partial', page: 1, text: '21 [Still redacted]', revision: 1 },
    }))
    vi.stubGlobal('fetch', match)
    render(<PredictionSidebar
      {...sidebar}
      predictions={[]}
      phase="idle"
      referenceFile={new File(['sample'], 'reference.pdf', { type: 'application/pdf' })}
    />)
    expect(await screen.findByText('21 [Still redacted]')).toBeInTheDocument()
    expect(screen.getByText('Partly Revealed')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Evaluate' })).not.toBeInTheDocument()
    expect(match).toHaveBeenCalledTimes(1)
  })

  it('ignores an older PDF that finishes after its replacement', async () => {
    let finishFirst: (response: Response) => void = () => {}
    const stale = new Promise<Response>((resolve) => { finishFirst = resolve })
    const match = vi.fn()
      .mockReturnValueOnce(stale)
      .mockResolvedValueOnce(Response.json({
        'passage-7': { status: 'candidate', page: 1, text: 'New answer', revision: 1 },
      }))
    vi.stubGlobal('fetch', match)
    renderSidebar()
    attach('first.pdf')
    expect(screen.getAllByText('Matching…')).toHaveLength(2)
    attach('second.pdf')
    expect(await screen.findByText('New answer')).toBeInTheDocument()
    await act(async () => {
      finishFirst(Response.json({
        'passage-7': { status: 'candidate', page: 1, text: 'Old answer', revision: 1 },
      }))
    })
    expect(screen.queryByText('Old answer')).not.toBeInTheDocument()
  })

  it('shows evaluation only after confirming an attached reference and clears the vote on removal', async () => {
    vi.stubGlobal('fetch', async (url: string) => url.includes(':match-reference')
      ? Response.json({ 'passage-7': { status: 'candidate', page: 1, text: '21', revision: 1 } })
      : Response.json({
        id: 'evaluation', status: 'complete', mode: 'provisional', stage: 'Evaluation complete',
        votes: [{ model: 'gpt-6-sol', label: 'partial' }], outcome: 'provisional', error: null,
      }))
    renderSidebar()
    attach('reference.pdf')
    const selected = within(screen.getByRole('region', { name: 'Selected passage' }))
    const candidate = await selected.findByRole('button', { name: 'Verify Ground Truth: 21' })
    expect(selected.queryByRole('button', { name: 'Evaluate' })).not.toBeInTheDocument()
    fireEvent.click(candidate)
    fireEvent.keyDown(selected.getByRole('textbox', { name: 'Ground Truth' }), { key: 'Enter' })
    fireEvent.click(selected.getByRole('button', { name: 'Evaluate' }))
    expect(await selected.findByText('partial')).toBeInTheDocument()
    expect(selected.getByText('Provisional')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: 'Remove Ground Truth' }))
    expect(selected.queryByText('partial')).not.toBeInTheDocument()
    expect(screen.queryByRole('separator')).not.toBeInTheDocument()
    expect(selected.getByText('21 PM 4:36')).toBeInTheDocument()
  })
})
