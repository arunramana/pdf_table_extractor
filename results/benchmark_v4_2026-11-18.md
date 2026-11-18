# Table detection benchmark v4: small neural net, Nov 18 2026

Same setup as v2 and v3: 948 pages and 1,194 tables, with the 231 dev pages left out. Times come from a single-core run on 300 pages.

**The net.** A 118k-weight U-Net (0.5 MB ONNX, run with onnxruntime only). Its input is a 256x192 map of word boxes, number words, horizontal and vertical rules, and wide gaps between words; the page is never rendered. Each output blob is snapped to the exact word and rule edges.
It was trained on 4,000 FinTabNet *train* pages from 303 companies, none of which are in the benchmark, plus the 231 dev pages. Best held-out pixel F1 was 0.974.

**Hybrid (align_nn_lgbm).** The net's boxes and the alignment/MDL candidates go into one pool. LightGBM chooses among them using the alignment features plus the net's mean probability inside each box and in a ring around it. It is out-of-fold, grouped by document or company.

**Also fixed:** a full drawn grid now keeps its edges as the table box. This was the cause of the BRGM drop in v3.

## Overall

| Method | Recall@0.5 | Precision@0.5 | F1@0.5 | F1@0.8 | ms/page, 1 core |
|---|---|---|---|---|---|
| **Hybrid: align + net + LightGBM** | 0.959 | 0.949 | **0.954** | 0.884 | **65** |
| PyMuPDF | 0.951 | 0.956 | **0.954** | **0.935** | 728 |
| Net alone | 0.963 | 0.882 | 0.921 | 0.865 | 51 |
| Align + LightGBM (v3 best) | 0.829 | 0.913 | 0.869 | 0.764 | 53 |
| Align (MDL only) | 0.777 | 0.797 | 0.787 | 0.689 | 53 |
| Camelot stream (200 pages) | 0.669 | 0.575 | 0.619 | 0.283 | slow |
| pdfplumber | 0.329 | 0.341 | 0.335 | 0.313 | 105 |

## F1@0.5 / F1@0.8 by dataset

| Method | FinTabNet (746) | ICDAR-2013 (141) | BRGM (307) |
|---|---|---|---|
| Hybrid | 0.954 / 0.897 | 0.918 / 0.819 | **0.969** / 0.881 |
| PyMuPDF | 0.953 / 0.930 | **0.960 / 0.924** | 0.952 / **0.952** |
| Net alone | 0.946 / 0.918 | 0.912 / 0.813 | 0.869 / 0.770 |
| Align + LightGBM | 0.854 / 0.724 | 0.868 / 0.800 | 0.908 / 0.846 |

## What it says

- **Finding tables:** the hybrid ties PyMuPDF overall (0.954 vs 0.954) and beats it on BRGM (0.969 vs 0.952), at about 11x the speed on one core.
- **Box edges are still behind:** 0.884 vs 0.935 at overlap 0.8. The biggest gaps are ICDAR (0.82 vs 0.92) and BRGM (0.88 vs 0.95).
- **The net helps most on FinTabNet**, but it was trained on other FinTabNet companies, so this is partly home-field advantage. On ICDAR and BRGM it only saw 9 dev documents, so those are the fairer test of how well it generalises.
- **The raw pooled list (align_nn) is not meant to be used on its own** (F1 0.749). It only makes sense with the LightGBM picker.
- **Speed, mean ms per page on one core:** hybrid 26 ms reading + 48 ms guessing; net alone 29 + 30.
- **Errors:** only Camelot, on 9 copy-protected BRGM pages.
