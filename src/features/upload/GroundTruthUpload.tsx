import { useRef, useState } from 'react'
import { validatePdfFile } from './fileValidation'

interface GroundTruthUploadProps {
  file: File | null
  onFileChange: (file: File | null) => void
  showOptional?: boolean
}

export function GroundTruthUpload({ file, onFileChange, showOptional }: GroundTruthUploadProps) {
  const input = useRef<HTMLInputElement>(null)
  const uploadButton = useRef<HTMLButtonElement>(null)
  const [error, setError] = useState<string | null>(null)

  return (
    <div className="ground-truth-upload">
      <input
        ref={input}
        type="file"
        hidden
        aria-label="Ground Truth PDF"
        accept="application/pdf,.pdf"
        onChange={(event) => {
          const selected = event.currentTarget.files?.[0]
          event.currentTarget.value = ''
          if (!selected) return
          const validation = validatePdfFile(selected)
          if (!validation.ok || selected.size === 0) {
            setError('Choose an unredacted PDF.')
            return
          }
          setError(null)
          onFileChange(selected)
        }}
      />
      <button
        ref={uploadButton}
        type="button"
        className="secondary-button"
        onClick={() => input.current?.click()}
      >
        {file ? 'Replace Ground Truth' : 'Upload Ground Truth'}
      </button>
      {file ? (
        <>
          <span className="ground-truth-filename" title={file.name}>{file.name}</span>
          <button
            type="button"
            className="text-button"
            aria-label="Remove Ground Truth"
            onClick={() => {
              setError(null)
              onFileChange(null)
              uploadButton.current?.focus()
            }}
          >
            Remove
          </button>
        </>
      ) : showOptional ? (
        <span className="ground-truth-optional">Optional</span>
      ) : null}
      {error ? <p className="upload-error" role="alert">{error}</p> : null}
    </div>
  )
}
