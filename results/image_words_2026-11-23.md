# Tables from the rendered image (23 Nov 2026)

Branch `render-ocr`, built on `icdar-gap` 9925d9b. Plan steps 3 and 2: render
the table area (or the whole page), read it, and feed it into the same
table finder and rows-and-columns step. Same benchmark and paper scoring as
before: 1,179 pages, dev pages left out. Tests pass (9/9). Run in the cloud
container (Linux, Python 3.13, 4 cores, 1 core per worker).

## What changed

New `tablefind/ocr.py`. It renders a page or a box with pdfium and reads it
into an ordinary `PageData`, so nothing downstream changes:

* **Words**: OCR with RapidOCR (PP-OCRv6 models, 31 MB, run on onnxruntime,
  which tablefind already uses; no PyTorch). Optional extra:
  `pip install ".[ocr]"`. Each word box is shrunk to its ink and given its
  line's ink height, padded like a font box. Without this the detector's
  loose boxes hid the gaps between cells ("Central 1,515" read as one cell).
  `ocr_engine="tesseract"` uses an installed Tesseract instead (not scored).
* **Drawn rules**: long thin runs of dark pixels (numpy only), so ruled
  tables keep their grid when read from an image.

`find_tables(..., words=...)` (CLI `--words`):

| words | what it does |
|---|---|
| `auto` (default) | text layer; a page with no text layer, or a picture with no text in it, is read with OCR (a cheap ink check skips photos) |
| `pdf` | text layer only (the old behaviour) |
| `image` | as auto, then each found table's area is rendered once and its cells are built from the image |
| `scan` | ignore the text layer and drawings; read the whole rendered page |

`Table.source` says `"pdf"` or `"image"`. Without the OCR extra, `auto`
falls back to `pdf`. `examples/sample-scanned.pdf` is `sample.pdf` as blurred,
slightly skewed JPEG pictures; it gives the same tables as the text version.

## Results (GriTS-Con, F1 weighted by structure, dev pages left out)

| Dataset | pdf (= icdar-gap) | auto (new default) | image | scan | Docling |
|---|---|---|---|---|---|
| ICDAR | 0.838 | 0.838 | 0.798 | 0.795 | 0.90 |
| BRGM | 0.795 | 0.795 | 0.764 | 0.762 | 0.80 |
| FinTabNet | 0.887 | 0.887 | 0.850 | 0.847 | – |

Detection (Raw F1): auto lifts BRGM from 0.976 to 0.981; scan keeps
0.936 / 0.964 / 0.953 (ICDAR / BRGM / FinTabNet) without any text layer.

Full rows:

| Mode | Dataset | Raw | GriTS-Top | GriTS-Con | TEDS |
|---|---|---|---|---|---|
| auto | ICDAR | 0.932 | 0.897 | 0.838 | 0.810 |
| auto | BRGM | 0.981 | 0.887 | 0.795 | 0.742 |
| auto | FinTabNet | 0.952 | 0.924 | 0.887 | 0.854 |
| image | ICDAR | 0.932 | 0.881 | 0.798 | 0.764 |
| image | BRGM | 0.974 | 0.868 | 0.764 | 0.706 |
| image | FinTabNet | 0.955 | 0.916 | 0.850 | 0.816 |
| scan | ICDAR | 0.936 | 0.882 | 0.795 | 0.767 |
| scan | BRGM | 0.964 | 0.863 | 0.762 | 0.705 |
| scan | FinTabNet | 0.953 | 0.911 | 0.847 | 0.809 |

How the rescorer was handled. The benchmark's rescorer is out-of-fold and
retrained on each run's candidates, and retraining alone moves scores by
about 0.005. So "auto" is scored with fold models learnt on the "pdf" run
(new `score --rescorer-from`), which isolates what the OCR changed. "image"
has the same candidates as "auto". "scan" with its own folds is in the table;
with fold models learnt on text-layer candidates, as the shipped rescorer
is, it scores ICDAR 0.784, BRGM 0.762, FinTabNet 0.846. So the shipped
rescorer works on scans without retraining.

## Speed

| Mode | Benchmark (1 core) | API, 4 cores (ICDAR eu-002) |
|---|---|---|
| pdf / auto | 62 ms per page | 0.04 s per page |
| image | 4.2 s per page (median) | 0.57 s per page |
| scan | 10.6 s per page (median) | 4.3 s per page (sample scan: 2.9 s) |

OCR is about 98% of the time in image and scan modes; recognition costs
more than detection.

## Honest reading

* **Born-digital pages are unchanged** by the new default. Only 18 of
  1,179 pages have a textless picture that passes the ink check. On 3 of
  them (BRGM) the picture *is* the table, and those tables are now found
  (IoU 0.92 to 0.94).
* **Reading cells from pixels costs about 0.04 GriTS-Con** against the
  text layer, on every dataset. That is the price of OCR errors and looser
  word boxes. So `image` is for PDFs with a broken text layer, not a
  default.
* **Simulated scans hold up**: detection stays at 0.94 to 0.96 and content
  at 0.76 to 0.85. Tables from scans now score above every rule-based
  tool's text-layer scores in the paper (ICDAR: PyMuPDF and Camelot 0.51).
  But these "scans" are clean renders: no noise, skew, or low resolution.
  Real scans will score lower, and this benchmark has no real scans to
  measure that on.
* **Not handled**: sideways tables on rotated pages are OCR'd in the page's
  own frame, so the text is sideways (as with the text layer today). OCR
  needs about 30 MB of models and opencv-python-headless (a rapidocr
  dependency).

## Next

* A real scanned test set (for example scanned FinTabNet pages, or
  ICDAR-2019 cTDaR "modern" scans) to measure real scans.
* Cheaper OCR: the recognition model on only the lines inside table areas,
  or a smaller Latin-only recognition model.
* Normalising OCR look-alikes (S/$, — / -, O/0 in number columns) before
  building cells.
