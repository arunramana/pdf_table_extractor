# Table detection benchmark, Nov 17 2026

Finding table boxes only (not cells). A table counts as found when the box overlaps the true one by IoU >= 0.5 (or 0.8).
Run on Arun's PC (Windows, 16 cores). Timings are from the single-core run (300 random pages), because 14 parallel workers inflate per-page times.

Data: ICDAR-2013 (128 pages, 156 tables), Table-BRGM geology reports (251 pages, 346 tables), FinTabNet financial filings (800 random test pages, 953 tables).
No research-paper set yet: PubTables is about 42 GB and Table-arXiv isn't hosted as a download.

## Overall (1,179 pages, 1,455 tables)

| Method | Recall@0.5 | Precision@0.5 | F1@0.5 | F1@0.8 | ms/page, 1 core |
|---|---|---|---|---|---|
| PyMuPDF (AGPL, baseline) | 0.953 | 0.953 | 0.953 | 0.934 | 697 |
| Ours: graph on pdfplumber reader | 0.676 | 0.674 | 0.675 | 0.493 | not timed alone |
| Ours: graph + LightGBM | 0.443 | 0.876 | 0.588 | 0.456 | 22 |
| Ours: graph (pdfium reader) | 0.482 | 0.504 | 0.493 | 0.370 | 22 |
| Camelot stream (200 pages) | 0.674 | 0.551 | 0.606 | 0.294 | ~720* |
| Camelot lattice (200 pages) | 0.227 | 0.902 | 0.363 | 0.350 | ~5,150* |
| pdfplumber find_tables | 0.306 | 0.316 | 0.311 | 0.291 | 94 |
| Ours: rules v1 (first script) | 0.588 | 0.190 | 0.287 | 0.203 | 158 |

\* Camelot was only timed in the 14-worker run, so its times are inflated.

## F1@0.5 by dataset

| Method | ICDAR-2013 | BRGM | FinTabNet |
|---|---|---|---|
| PyMuPDF | 0.964 | 0.950 | 0.952 |
| Ours: graph on pdfplumber reader | 0.733 | 0.853 | 0.602 |
| Ours: graph + LightGBM | 0.783 | 0.835 | 0.430 |
| Ours: graph | 0.723 | 0.790 | 0.345 |
| Ours: rules v1 | 0.557 | 0.896 | 0.170 |
| pdfplumber | 0.693 | 0.913 | 0.024 |
| Camelot stream | 0.649 | 0.561 | 0.607 |
| Camelot lattice | 0.820 | 0.747 | 0.024 |

## What it says

- Speed: the graph guesser takes 22 ms a page on one core (19 ms reading the PDF, 6 ms guessing). That's 32x faster than PyMuPDF and 7x faster than rules v1.
- Accuracy: PyMuPDF is far ahead. Our main gap is borderless financial tables: the graph finds only 34% of FinTabNet tables as candidates, so LightGBM can't recover them.
- LightGBM works as a filter: precision goes from 0.50 to 0.88, but recall can only drop.
- The fast pdfium reader loses accuracy against the pdfplumber reader (FinTabNet 0.34 vs 0.60), so its word grouping needs fixing.
- Errors: only Camelot, 14 pages where BRGM PDFs forbid text extraction.

Raw outputs: results\full and results\speed1 on Arun's PC.
