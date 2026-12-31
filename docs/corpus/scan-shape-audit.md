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

The fixture CSV records the SHA-256 of each PDF and the visual marks. Public copies are available from Internet Archive under `cia-readingroom-document-<digits>` as `<digits>.pdf`, where the digits follow the C in the table. Supply the PDFs from both rounds in any filenames. To run the original ten alone, append `-k C0` to the command below. From the backend directory in an environment with Tesseract and the project's test dependencies, run:

```sh
REDACTED_SCAN_AUDIT_DIR=/path/to/pdfs python -m pytest tests/documents/test_scan_audit.py -q
```

The supplied directory must contain every file selected for the test. The regression tests for generated layouts run independently of the optional scan directory.


## Second audit

Ten further public CIA bulletin releases span 43 scanned pages. Some releases contain selected pages from the printed issue. The live search index contained 14,549,269 passages (index UUID `3ZCuQI_fTWmdARhtcBWVGw`). For each PDF we checked the printed issue date against the bulletin inventory, release and catalog ID variants against the live index, and exact sequences of nine OCR words sampled across the document. None of the ten had a matching bulletin record in these checks. The June 1964, January 1973 and February 1973 releases had zero sampled phrase hits. The October issues share some wording with the President’s Daily Brief and, on October 11, other contemporary reporting. Those seven are useful for checking detection, but related text is retrievable for a prediction experiment. The screen does not establish what a model encountered during training. [Queries and matching record IDs](cib-round-2-library-screen.csv)

| Public PDF by printed date | Pages | Marked cutouts found, before → after | False hits at exclusions, before → after | Body phrases found elsewhere |
| --- | ---: | ---: | ---: | ---: |
| [1964-06-29](https://archive.org/download/cia-readingroom-document-0000839321/0000839321.pdf) | 4 | 0 → 9 of 9 | 2 → 0 of 8 | 0 of 32 |
| [1973-01-30](https://archive.org/download/cia-readingroom-document-00122628/00122628.pdf) | 3 | 2 → 8 of 8 | 0 → 0 of 4 | 0 of 32 |
| [1973-02-17](https://archive.org/download/cia-readingroom-document-0005758211/0005758211.pdf) | 2 | 0 → 4 of 4 | 0 → 0 of 2 | 0 of 8 |
| [1973-10-06](https://archive.org/download/cia-readingroom-document-51112a4a993247d4d8394437/51112a4a993247d4d8394437.pdf) | 3 | 0 → 7 of 7 | 1 → 0 of 4 | 1 of 32 |
| [1973-10-09](https://archive.org/download/cia-readingroom-document-51112a4a993247d4d8394442/51112a4a993247d4d8394442.pdf) | 4 | 0 → 5 of 5 | 0 → 0 of 4 | 1 of 32 |
| [1973-10-11](https://archive.org/download/cia-readingroom-document-51112a4a993247d4d839441a/51112a4a993247d4d839441a.pdf) | 5 | 0 → 4 of 4 | 0 → 0 of 7 | 2 of 32 |
| [1973-10-13](https://archive.org/download/cia-readingroom-document-51112a4a993247d4d83943f1/51112a4a993247d4d83943f1.pdf) | 7 | 0 → 6 of 6 | 0 → 0 of 8 | 4 of 32 |
| [1973-10-16](https://archive.org/download/cia-readingroom-document-51112a4a993247d4d8394453/51112a4a993247d4d8394453.pdf) | 5 | 0 → 4 of 4 | 0 → 0 of 5 | 2 of 32 |
| [1973-10-20](https://archive.org/download/cia-readingroom-document-51112a4a993247d4d839442c/51112a4a993247d4d839442c.pdf) | 5 | 0 → 4 of 4 | 0 → 0 of 5 | 1 of 32 |
| [1973-10-23](https://archive.org/download/cia-readingroom-document-51112a4a993247d4d839442b/51112a4a993247d4d839442b.pdf) | 5 | 0 → 5 of 5 | 1 → 0 of 6 | 1 of 32 |

The baseline at `9c56d2a` found 2 of 56 sampled targets and returned four false hits across 53 sampled exclusion points. The revised detector found all 56 and left all 53 exclusion points clear. Three exclusions on the large cover lettering, one on a scan rail and one on a map symbol were added during inspection of the overlays. Both versions were scored on the same final marks.

The new sample covers grainy black rectangles with scratches, lightly outlined white cutouts with a distant release stamp, narrow slanted strips, overlapping paste-ups, and scan borders interrupted by release lettering. Controls include map symbols, seals, bold display lettering, ordinary white space and printed prose. The marks cover all ten PDFs and are a sample of locations. Further layouts may still require manual review. One synthetic check also places a blackout against a scanner frame. These geometric rules are application preprocessing additions to the research workflow. No model completions or hidden-text scores are involved.
