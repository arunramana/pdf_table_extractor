# Table detection benchmark v2: line alignment + compression scoring, Nov 18 2026

Finding table boxes, scored at IoU >= 0.5 (and 0.8). The 231 dev pages used while building are left out of every score.
Full run: 948 pages, 1,194 tables. Times come from a separate single-core run on 300 of those pages (parallel runs inflate per-page times).
LightGBM scores are out-of-fold: trained on 4/5 of the documents (companies, for FinTabNet) and scored on the other 1/5.

## Overall

| Method | Recall@0.5 | Precision@0.5 | F1@0.5 | F1@0.8 | ms/page, 1 core |
|---|---|---|---|---|---|
| PyMuPDF (AGPL, baseline) | 0.951 | 0.956 | 0.954 | 0.935 | 705 |
| **New: align + LightGBM** | 0.818 | 0.908 | **0.861** | 0.734 | **30** |
| **New: align (MDL score only)** | 0.741 | 0.786 | **0.763** | 0.647 | **30** |
| Camelot stream (200 pages) | 0.661 | 0.568 | 0.611 | 0.283 | slow |
| Graph + LightGBM (v1) | 0.468 | 0.865 | 0.608 | 0.462 | 29 |
| Graph (v1) | 0.503 | 0.546 | 0.524 | 0.391 | 29 |
| Camelot lattice (200 pages) | 0.220 | 0.931 | 0.356 | 0.343 | slow |
| pdfplumber | 0.329 | 0.341 | 0.335 | 0.312 | 85 |
| Rules v1 (first script) | 0.607 | 0.220 | 0.323 | 0.237 | 160 |

## F1@0.5 by dataset

| Method | FinTabNet (financial, 746 tables) | ICDAR-2013 (141) | BRGM reports (307) |
|---|---|---|---|
| PyMuPDF | 0.953 | 0.960 | 0.952 |
| New: align + LightGBM | 0.838 | 0.864 | 0.915 |
| New: align | 0.758 | 0.815 | 0.750 |
| Graph + LightGBM | 0.416 | 0.789 | 0.874 |
| Graph | 0.344 | 0.752 | 0.836 |
| pdfplumber | 0.027 | 0.672 | 0.916 |
| Camelot stream | 0.625 | 0.643 | 0.519 |
| Rules v1 | 0.190 | 0.533 | 0.900 |

## Notes

- Biggest jump is on borderless financial tables: 0.34 -> 0.76 with MDL alone, 0.84 with LightGBM.
- Candidate recall (the ceiling for any rescorer) went from 0.51 to 0.86.
- Weak spot: BRGM's ruled tables. Plain align (0.750) is below graph (0.836) and pdfplumber (0.916), because the MDL score ignores drawn grid lines.
- F1@0.8 lags F1@0.5: boxes are often slightly off (headers, notes), which is a box-edge problem rather than a missed table.
- Speed per page: read 22 ms + guess 12 ms on average (median 30 ms total). About 23x faster than PyMuPDF.
- Errors: only Camelot, on 9 copy-protected BRGM pages.
- Reader fix in this round: pdfium text lines now get font-size heights like pdfplumber, so tightly spaced lines no longer merge.
