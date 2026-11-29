# A better grid chooser, and fine-tuning the Table Transformer (29 Nov 2026)

Branch `better-chooser`, built on main 4cdf0cd (stacked-value split, TATR fallback). Same
scoring as results/grid_mix_2026-11-29.md: paper GriTS-Con F1, dev pages left out, out of
fold with every file of one BRGM report in the same fold. New here: because BRGM's score
swings with how its few report families fall into folds, every text-layer number is the
**mean over 3 fold splits** (seeds 0, 1, 2), the same splits for every option.

## 1. The chooser

What decides, per table, between our grid and the Table Transformer's.

| Chooser (TATR v1.1, text layer, benchmark pages) | BRGM | ICDAR | FinTabNet |
|---|---|---|---|
| main: regression on the gain, gate on | 0.873 | 0.884 | 0.896 |
| main: regression on the gain, TATR on all tables | 0.875 | 0.893 | 0.898 |
| + grid-quality features, regression, all | 0.862 | 0.892 | 0.899 |
| + grid-quality features, classifier, all | 0.892 | 0.892 | 0.900 |
| **classifier, gate on (new default)** | **0.888** | **0.885** | **0.895** |
| **classifier, TATR on all tables** | **0.894** | **0.896** | **0.899** |
| best grid per table (upper bound) | 0.912 | 0.913 | 0.918 |
| Docling 2.154 | 0.919 | 0.895 | 0.796 |

* The win is the objective: a classifier ("is the Table Transformer's grid better?"),
  each table weighted by how much the choice changes its score, instead of a regression
  on the gain. BRGM +0.015 / +0.019, ICDAR and FinTabNet unchanged within 0.003.
* Grid-quality features that need no answer key (caption-like first row, rows that look
  like the second line of the row above, two values in one cell, columns mixing numbers
  and text, empty rows) did not help and are not used.
* Per fold split, BRGM ranges 0.876 to 0.906 (TATR on all: 0.881 to 0.906): one family
  (RP-61170-FR, about half of BRGM) moves it.
* Dev pages, TATR on all, seed 0: main 0.928 / 0.974 / 0.910, new 0.947 / 0.974 / 0.910.

**Scans.** On simulated scans the classifier picked the Table Transformer too often on
poor pages (FinTabNet poor 0.711 to 0.660). Dev scan pages chose a stricter threshold,
which helped poor pages but cost clean ones, so tables read with OCR keep main's gate and
chooser (`tatr_*_ocr_lgbm.txt`); scan scores are the same as main. Real scans:
0.670 / 0.792 (scanned / clean pictures), as main.

## 2. Fine-tuning the Table Transformer

Training data, none of it from benchmark pages (`train/tatr_data.py`):
* **6,000 synthetic tables** in the style of French geology reports (`train/synth.py`):
  French report vocabulary, label columns with wrapped text, number / range / yes-no /
  code columns, grouped two-row headers, labels spanning 2 to 4 rows, section rows,
  empty cells, five rule styles, header shading, eight fonts;
* **2,984 FinTabNet training tables** (data/fintabnet_train), rows, columns and spanning
  cells from their own answer keys.

Trained on the laptop GPU (RTX 4060, `train/finetune_tatr.py`): AdamW, lr 2e-5
(backbone 2e-6), batch 1 x 4 accumulation, held-out loss 0.57 to 0.33. About 12 minutes
an epoch. Exported to ONNX, same size (116 MB) and speed (about 0.8 s a table on one
thread).

| TATR model (text layer, benchmark pages) | alone BRGM / ICDAR / FinTabNet | with the classifier, all tables (3 splits) |
|---|---|---|
| v1.1 as released | 0.868 / 0.894 / 0.864 | 0.894 / 0.896 / 0.899 |
| fine-tuned, synthetic + FinTabNet (3 epochs) | 0.861 / 0.875 / **0.908** | 0.879 / 0.892 / **0.912** |
| fine-tuned, synthetic only (2 epochs) | 0.862 / 0.881 / 0.861 | 0.884 / 0.888 / 0.898 |
| both models, the chooser picks among three | | 0.884 / 0.898 / 0.912 |

Dev pages, TATR alone: as released 0.947 / 0.956 / 0.882; synthetic + FinTabNet
0.952 / 0.963 / 0.921; synthetic only 0.957 / 0.946 / 0.881.

* Fine-tuning on FinTabNet's own answer keys lifts FinTabNet by 0.04 alone, 0.013 after
  the chooser: the released model follows the cleaned FinTabNet.c conventions, the
  benchmark follows the original ones.
* The synthetic tables improve BRGM's *dev* pages a little but not the benchmark pages:
  they did not teach what the model gets wrong on the benchmark's BRGM tables. So the
  fine-tuned models are not shipped; the scripts are in `train/` and the models in
  `out/ft/run1`, `out/ft/run2` (local).

## Speed (100 text-layer pages, one thread)

| | median | mean |
|---|---|---|
| no fallback | 71 ms | 85 ms |
| fallback (gate on) | 152 ms | 325 ms |
| fallback on all tables | 701 ms | 743 ms |

Model files: the gate and choosers are 0.3 MB each (four now); the Table Transformer is
116 MB, unchanged.

## Honest reading

* BRGM: 0.873 to 0.888 (gate) / 0.875 to 0.894 (all tables), still 0.025 behind Docling's
  0.919. ICDAR stays at Docling's level (0.896 with all tables).
* The chooser is now 0.018 below the per-table upper bound on BRGM (it was 0.037).
* Fine-tuning did not help BRGM with synthetic data; it would need real BRGM-like tables
  with answer keys (other BRGM reports, labelled), which we do not have.
