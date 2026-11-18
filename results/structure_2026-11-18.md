# Rows and columns: benchmark, 18 Nov 2026

Brief step 5. Each table found is turned into a grid of cells (HTML) by
`tablefind/structure.py` and scored the way the paper does it
(soricm/table-extraction-benchmark; its scoring code is copied unchanged into
`bench/paper_metrics/`, MIT).

How it is scored, per page:
* predicted tables are paired with answer-key tables by IoU (Hungarian method);
* a pair counts as found if IoU >= 0.5, weighted by how well its grid matches:
  GriTS-Topology (rows, columns, spans), GriTS-Content (cell text in the right
  place), TEDS (tree edit distance);
* F1 over all predictions and answer-key tables. "Raw" is plain detection F1.

Run: `bench/run_structure.py`, 1,179 pages, 14 workers on the MSI PC.
Answer-key HTML matched for 1,451 of 1,455 tables.

## Does our scorer reproduce the paper? (all answer-key pages)

| Dataset | Method | Raw | Top | Con | TEDS | Paper Raw / Top / Con / TEDS |
|---|---|---|---|---|---|---|
| BRGM | pdfplumber | 0.913 | 0.773 | 0.688 | 0.677 | 0.74 / 0.63 / 0.56 / 0.54 |
| BRGM | Camelot | 0.818 | 0.803 | 0.738 | 0.729 | 0.83 / 0.76 / 0.68 / 0.68 |
| BRGM | PyMuPDF | 0.950 | 0.809 | 0.679 | 0.645 | 0.85 / 0.71 / 0.64 / 0.62 |
| ICDAR | pdfplumber | 0.693 | 0.552 | 0.493 | 0.468 | 0.63 / 0.50 / 0.43 / 0.41 |
| ICDAR | Camelot | 0.756 | 0.698 | 0.626 | 0.616 | 0.66 / 0.57 / 0.51 / 0.50 |
| ICDAR | PyMuPDF | 0.964 | 0.675 | 0.531 | 0.479 | 0.76 / 0.59 / 0.51 / 0.49 |

Our numbers are higher than the paper's, mostly in Raw (detection). The share
of a found table's grid that is right (Top / Raw) is close to the paper's:
pdfplumber 0.85 vs 0.85 on BRGM and 0.80 vs 0.79 on ICDAR; PyMuPDF 0.70 vs 0.78
on ICDAR; Camelot 0.98 vs 0.92 on BRGM. Likely reasons for the Raw gap: newer
library versions (pdfplumber 0.11.10 vs 0.11.6, PyMuPDF 2.1 vs 1.26.3) and our
CropBox coordinate fix. The paper may have had the same frame mismatch we found
and fixed. The method order on Raw matches the paper's.
So the structure scoring is reproduced. The detection part is not reproduced
exactly, and we cannot pin down the cause without the paper's prediction files.

## Benchmark (dev pages left out)

| Dataset | Method | Tables | Raw | GriTS-Top | GriTS-Con | TEDS |
|---|---|---|---|---|---|---|
| FinTabNet | **ours (hybrid)** | 746 | 0.956 | **0.856** | **0.797** | **0.748** |
| FinTabNet | ours (net only) | 746 | 0.946 | 0.848 | 0.792 | 0.745 |
| FinTabNet | PyMuPDF | 746 | 0.953 | 0.750 | 0.559 | 0.488 |
| FinTabNet | pdfplumber / Camelot | 746 | ~0.02 | ~0.02 | ~0.01 | ~0.01 |
| ICDAR | **ours (hybrid)** | 141 | 0.918 | **0.819** | **0.755** | **0.726** |
| ICDAR | ours (net only) | 141 | 0.912 | 0.815 | 0.750 | 0.722 |
| ICDAR | PyMuPDF | 141 | 0.960 | 0.684 | 0.542 | 0.488 |
| ICDAR | Camelot | 141 | 0.740 | 0.684 | 0.618 | 0.608 |
| ICDAR | pdfplumber | 141 | 0.672 | 0.550 | 0.497 | 0.474 |
| BRGM | ours (hybrid) | 307 | 0.967 | **0.823** | 0.682 | 0.634 |
| BRGM | ours (net only) | 307 | 0.869 | 0.771 | 0.695 | 0.649 |
| BRGM | Camelot | 307 | 0.797 | 0.782 | **0.720** | **0.710** |
| BRGM | PyMuPDF | 307 | 0.952 | 0.798 | 0.670 | 0.637 |
| BRGM | pdfplumber | 307 | 0.916 | 0.762 | 0.672 | 0.661 |

For reference, Docling in the paper scores Con 0.80 / TEDS 0.79 on BRGM and
0.90 / 0.90 on ICDAR. That is all answer-key pages and was not rerun here.

## Timing

All 14 workers ran at once, so every method shows about 4x its single-core
time. Compare methods with each other, not with earlier runs.
* ours (hybrid): median 618 ms per page; rows and columns 11 ms per candidate
  (about 3 ms single-core)
* pdfplumber 1,019 ms, Camelot 4,452 ms, PyMuPDF 6,899 ms (median)

## Takeaways

* Ours is best on financial tables (FinTabNet) and on ICDAR, by a wide margin
  over PyMuPDF on cell content (+0.24 Con on FinTabNet, +0.21 on ICDAR).
* On BRGM, Camelot is better on content (0.72 vs 0.68). BRGM has ruled grid
  tables whose cells hold several lines and rowspans, and rotated header text.
* Still well short of Docling on ICDAR (0.76 vs 0.90 Con).
* Biggest remaining errors (seen on dev pages): too many rows where a cell's
  text wraps, header cells split across lines, rowspans, and rotated text.
