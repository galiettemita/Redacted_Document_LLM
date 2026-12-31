# Irregular redaction audit

The sample comprises 52 pages from ten public Central Intelligence Bulletins. Visual review identified 86 outlined targets and 45 locations to exclude. The checks use page-relative coordinates taken from the rendered scans. Each target must correspond to exactly one passage. For a stepped or forked target, the marked points on different arms must belong to the same passage. Separate points in visible text, cover artwork, empty space and misregistered OCR must have zero hits. These checks measure passage selection at sampled locations. They do not establish pixel-perfect boundaries or measure hidden-text prediction accuracy.

| CIA release | Pages | Marked targets | Found before | False hits before |
| --- | ---: | ---: | ---: | ---: |
| C06224695 | 3 | 8 | 5 | 1 |
| C06224697 | 3 | 6 | 4 | 0 |
| C06224738 | 2 | 6 | 5 | 0 |
| C06224740 | 2 | 7 | 5 | 0 |
| C06224742 | 3 | 7 | 5 | 1 |
| C06224743 | 2 | 6 | 6 | 0 |
| C06224744 | 2 | 6 | 3 | 1 |
| C06498248 | 2 | 6 | 2 | 0 |
| C06232680 | 18 | 18 | 8 | 3 |
| C06232686 | 15 | 16 | 14 | 2 |

The prior implementation at `3bd5773` found 57 of the 86 sampled targets. The updated detector found all 86. False hits fell from eight to zero at the 45 sampled exclusion points. The sample includes extremely faint contours, shapes surrounding a visible sentence, boxes sharing a side, interrupted corners, labels obscured by hatching and almost page-sized boxes touching a frame. Shape tests also move, mirror and resize boxes on unrelated layouts and distinguish invisible scan OCR from a real painted PDF overlay.

The scans were screened against the live FOIArchive search index by bulletin inventory date, release ID variants and sample phrases. None was identified as an indexed copy. Some historical material repeats across records. A phrase from C06224742 also occurs in the President’s Intelligence Checklist for that date, and a short phrase from C06232686 occurs in unrelated records. This screen cannot establish absence from model pretraining.

The scan and OCR rules are application preprocessing additions. The comparison used the detection path without generating model completions. Unmarked white areas can be visually indistinguishable from unused paper. Other scan families and marks still need independent testing.

## Repeating the audit

The fixture CSV records the SHA-256 of each PDF and the visual marks. Public copies are available from Internet Archive under `cia-readingroom-document-<digits>` as `<digits>.pdf`, where the digits follow the C in the table. Supply the ten PDFs in any filenames. From the backend directory in an environment with Tesseract and the project's test dependencies, run:

```sh
REDACTED_SCAN_AUDIT_DIR=/path/to/pdfs python -m pytest tests/documents/test_scan_audit.py -q
```

The supplied directory must contain every audited file. The regression tests for generated layouts run independently of the optional scan directory.
