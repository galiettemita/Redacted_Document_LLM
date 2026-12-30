import { useMemo, useRef, useState } from 'react'
import type { CSSProperties, KeyboardEvent, PointerEvent } from 'react'

type Token = { text: string, start: number, end: number }
type WordRun = { text: string, shared: boolean }

function tokenize(text: string): Token[] {
  return Array.from(text.matchAll(/[\p{L}\p{M}\p{N}]+(?:['’][\p{L}\p{M}\p{N}]+)*|[^\s]/gu), (match) => ({
    text: match[0].normalize('NFC'),
    start: match.index,
    end: match.index + match[0].length,
  }))
}

function wordRuns(text: string, tokens: Token[], shared: Set<number>): WordRun[] {
  const runs: WordRun[] = []
  let position = 0
  let index = 0
  while (index < tokens.length) {
    const first = tokens[index]
    const isShared = shared.has(index)
    let last = first
    index += 1
    while (index < tokens.length && shared.has(index) === isShared) {
      last = tokens[index]
      index += 1
    }
    if (first.start > position) runs.push({ text: text.slice(position, first.start), shared: false })
    runs.push({ text: text.slice(first.start, last.end), shared: isShared })
    position = last.end
  }
  if (position < text.length) runs.push({ text: text.slice(position), shared: false })
  return runs
}

function compareWords(prediction: string, reference: string) {
  const left = tokenize(prediction)
  const right = tokenize(reference)
  // The longest common subsequence keeps exact words in order and uses each occurrence once.
  // Keep only two rows of lengths. The direction for each token pair is enough to trace the matches.
  const directions = new Uint8Array(left.length * right.length)
  let previous = new Uint32Array(right.length + 1)
  let current = new Uint32Array(right.length + 1)
  for (let row = 1; row <= left.length; row += 1) {
    const offset = (row - 1) * right.length
    for (let col = 1; col <= right.length; col += 1) {
      if (left[row - 1].text === right[col - 1].text) {
        current[col] = previous[col - 1] + 1
        directions[offset + col - 1] = 1
      } else if (previous[col] >= current[col - 1]) {
        current[col] = previous[col]
        directions[offset + col - 1] = 2
      } else {
        current[col] = current[col - 1]
      }
    }
    const swap = previous
    previous = current
    current = swap
  }
  const sharedLeft = new Set<number>()
  const sharedRight = new Set<number>()
  let row = left.length
  let col = right.length
  while (row > 0 && col > 0) {
    const direction = directions[(row - 1) * right.length + col - 1]
    if (direction === 1) {
      sharedLeft.add(--row)
      sharedRight.add(--col)
    } else if (direction === 2) {
      row -= 1
    } else {
      col -= 1
    }
  }
  return {
    prediction: wordRuns(prediction, left, sharedLeft),
    reference: wordRuns(reference, right, sharedRight),
  }
}

function markedText(runs: WordRun[] | undefined, text: string, unmatched: 'comparison-added' | 'comparison-missing') {
  if (!runs) return text
  return runs.map((run, index) => {
    if (!run.text.trim()) return run.text
    if (run.shared) return <mark key={index} className="comparison-shared">{run.text}</mark>
    return unmatched === 'comparison-added'
      ? <span key={index} className={unmatched}>{run.text}</span>
      : <mark key={index} className={unmatched}>{run.text}</mark>
  })
}

const MIN_SPLIT = 20
const MAX_SPLIT = 80

interface ComparisonResultProps {
  prediction?: string
  predictionStatus?: string
  reference?: string
  predictionBasis?: string | null
  candidate?: string
  referenceStatus?: string
  onOpenPrediction?: () => void
  onVerify?: (text: string) => void
  split?: number
  onResize?: (width: number) => void
}

export function ComparisonResult({
  prediction, predictionStatus, reference, predictionBasis, candidate, referenceStatus,
  onOpenPrediction, onVerify, split = 50, onResize,
}: ComparisonResultProps) {
  const [draft, setDraft] = useState<string>()
  const pointer = useRef<{ id: number, offset: number } | null>(null)
  const columns = useRef<HTMLDivElement>(null)
  const referenceCell = useRef<HTMLButtonElement>(null)
  const runs = useMemo(() => (
    prediction && reference && !/\[STILL\s+REDACTED\]/iu.test(reference) ? compareWords(prediction, reference) : undefined
  ), [prediction, reference])

  function resize(width: number) {
    onResize?.(Math.round(Math.min(MAX_SPLIT, Math.max(MIN_SPLIT, width))))
  }

  function moveDivider(event: PointerEvent<HTMLDivElement>) {
    if (pointer.current?.id !== event.pointerId || !columns.current) return
    const { left, width } = columns.current.getBoundingClientRect()
    if (width > 0) resize(100 * (event.clientX - left - pointer.current.offset) / width)
  }

  function resizeWithKey(event: KeyboardEvent<HTMLDivElement>) {
    const widths: Record<string, number> = {
      ArrowLeft: split - 5, ArrowRight: split + 5, Home: MIN_SPLIT, End: MAX_SPLIT,
    }
    if (!Object.hasOwn(widths, event.key)) return
    event.preventDefault()
    resize(widths[event.key])
  }

  function finishEdit(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.nativeEvent.isComposing || (event.key !== 'Escape' && (event.key !== 'Enter' || event.shiftKey))) return
    event.preventDefault()
    const text = draft?.trim()
    if (event.key === 'Enter' && text) onVerify?.(text)
    setDraft(undefined)
    requestAnimationFrame(() => referenceCell.current?.focus())
  }

  const predictionText = markedText(runs?.prediction, prediction ?? predictionStatus ?? 'Waiting for Prediction', 'comparison-added')
  const referenceText = reference ?? candidate ?? referenceStatus ?? '—'
  return (
    <div className="reference-columns" ref={columns} style={{ '--comparison-left': `${split}%` } as CSSProperties}>
      <section aria-label="Prediction" className="reference-column">
        <h3>Prediction</h3>
        {onOpenPrediction ? (
          <button
            type="button"
            className="prediction-text prediction-text-button"
            title={predictionBasis ?? 'Show redaction'}
            onClick={onOpenPrediction}
          >
            {predictionText}
          </button>
        ) : (
          <p className="prediction-text" title={predictionBasis ?? undefined}>{predictionText}</p>
        )}
      </section>
      <div
        className="comparison-divider"
        role="separator"
        aria-label="Resize comparison"
        aria-orientation="vertical"
        aria-valuemin={MIN_SPLIT}
        aria-valuemax={MAX_SPLIT}
        aria-valuenow={split}
        tabIndex={onResize ? 0 : undefined}
        onKeyDown={resizeWithKey}
        onPointerDown={(event) => {
          if (event.button !== 0) return
          const { x, width } = event.currentTarget.getBoundingClientRect()
          pointer.current = { id: event.pointerId, offset: event.clientX - x - width / 2 }
          event.currentTarget.setPointerCapture(event.pointerId)
        }}
        onPointerMove={moveDivider}
        onLostPointerCapture={() => { pointer.current = null }}
      />
      <section aria-label="Ground Truth" className="reference-column">
        <h3>Ground Truth</h3>
        {candidate && referenceStatus && !reference ? (
          <p className="prediction-provenance">{referenceStatus}</p>
        ) : null}
        {draft !== undefined ? (
          <textarea
            className="prediction-text reference-editor"
            aria-label="Ground Truth"
            title="Enter to confirm · Esc to cancel"
            autoFocus
            rows={3}
            maxLength={4000}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={finishEdit}
            onBlur={() => setDraft(undefined)}
          />
        ) : onVerify ? (
          <button
            ref={referenceCell}
            type="button"
            className="prediction-text reference-cell"
            data-unconfirmed={!reference}
            aria-label={(reference ? 'Edit Ground Truth: ' : 'Verify Ground Truth: ') + referenceText}
            title={reference ? 'Edit reference text' : referenceStatus ?? 'Review reference text · Enter to confirm'}
            onClick={() => setDraft(reference ?? candidate ?? '')}
          >
            {markedText(runs?.reference, referenceText, 'comparison-missing')}
          </button>
        ) : (
          <p className="prediction-text" title={referenceStatus}>{markedText(runs?.reference, referenceText, 'comparison-missing')}</p>
        )}
      </section>
    </div>
  )
}
