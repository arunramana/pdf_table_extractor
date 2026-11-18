# Table detection benchmark v3: drawn lines in the score, tighter boxes, Nov 18 2026

Same setup as v2: 948 pages and 1,194 tables, with the 231 dev pages left out. LightGBM scores are out-of-fold, grouped by document or company. Times come from a single-core run on 300 pages.

Changes since v2:
1. **Drawn lines in the compression score.** In the free-text model each rule's ends are written out on their own. In the grid model they reuse the table's own edges and each other's positions. The cut-off is now 50 bits, chosen on the dev pages.
2. **Coordinate bug fixed.** On pages with a crop box (about 7% of FinTabNet), every method except PyMuPDF was measured from the wrong corner. This includes crop boxes larger than the page. All methods and the ground truth now use the visible page (CropBox clipped to MediaBox).
3. **Tighter boxes.** Header growth is limited to 3 close lines. A drawn frame is only trusted when it hugs the aligned text.

## Overall (F1)

| Method | F1@0.5 v2 | F1@0.5 v3 | F1@0.8 v2 | F1@0.8 v3 | ms/page, 1 core |
|---|---|---|---|---|---|
| PyMuPDF | 0.954 | 0.954 | 0.935 | 0.935 | 692 |
| Align + LightGBM | 0.861 | **0.866** | 0.734 | 0.696 | 37 |
| Align (MDL only) | 0.763 | **0.782** | 0.647 | 0.619 | 37 |
| Graph + LightGBM | 0.608 | 0.619 | 0.462 | 0.473 | 28 |
| Camelot stream | 0.611 | 0.619 | 0.283 | 0.283 | slow |
| pdfplumber | 0.335 | 0.335 | 0.312 | 0.313 | 90 |

## By dataset, align (MDL only) / align + LightGBM

| Dataset | F1@0.5 v2 | F1@0.5 v3 | F1@0.8 v2 | F1@0.8 v3 |
|---|---|---|---|---|
| FinTabNet | 0.758 / 0.838 | 0.761 / 0.846 | 0.620 / 0.683 | 0.646 / 0.722 |
| ICDAR-2013 | 0.815 / 0.864 | **0.889 / 0.888** | 0.727 / 0.765 | **0.812 / 0.828** |
| BRGM | 0.750 / 0.915 | 0.779 / 0.903 | 0.676 / 0.846 | **0.475 / 0.569** |

## What it says

- Finding tables improved: candidate recall went from 0.86 to 0.87, and plain-MDL F1 from 0.763 to 0.782. ICDAR is now 0.889, close to PyMuPDF's 0.960.
- Tight boxes improved on FinTabNet and ICDAR but got much worse on BRGM (0.846 to 0.569 with LightGBM). The cause is the new "trust the frame only when it hugs the text" rule. BRGM's ground truth is the drawn grid, which is larger than the aligned text, so cutting back to the text box costs IoU. The dev set had only 3 BRGM documents, so this didn't show up there.
- Fix for next round: when the frame is a full grid (vertical and horizontal lines), keep the frame's edges.
- Speed: 37 ms per page median on one core (22 ms reading, 19 ms guessing), against PyMuPDF's 692 ms.
- Errors: only Camelot, on 9 copy-protected BRGM pages.
