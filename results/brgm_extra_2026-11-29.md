# Real BRGM-style training tables, labelled by Docling (29 Nov 2026)

Branch `brgm-extra`, built on main fe1038c. Same scoring as before: GriTS-Con F1 on the
benchmark pages (dev pages apart), out of fold with every file of one BRGM report in the
same fold, **mean of 3 fold splits**.

## The data

* **29 public BRGM reports** from BRGM's own report server (infoterre.brgm.fr/rapports),
  found by web search: RP-50798, 52341, 52407, 52913, 52952, 52970, 53967, 54470, 54711,
  55197, 55219, 55278, 55674, 55969, 56771, 57084, 57352, 57468, 57488, 58853, 59073,
  59891, 60516, 61352, 61758, 62652, 66250, 66346, 71321 (all -FR). None of them is one of
  the 13 benchmark reports. 224 MB, 2,828 pages: seismic hazard and microzonation,
  liquefaction, ground movements, inventories, risk scenarios (Mayotte, Antilles,
  Réunion, mainland France). Kept on this PC only, for training: BRGM's reports may not be
  reproduced without its permission, so neither the PDFs nor anything copied from them
  goes in the repository.
* tablefind found tables on 1,119 pages; **Docling** (TableFormer, no OCR) ran on those
  pages and found 552 tables (about 9 s a page; 8 processes, about 25 minutes).
* On each Docling table box, our grid and the Table Transformer's were read and scored
  against Docling's HTML (`train/brgm_extra_agree.py`). Docling agrees (GriTS-Con at least
  0.95) with the transformer on 222 tables, with our grid on 126, with either on **237**.
  Mean agreement: transformer 0.816, ours 0.752.

Docling is the answer key here: where it is wrong, these labels are wrong. Keeping only
tables where it agrees with one of our two readers is the filter against that.

## 1. Chooser trained with the extra tables

The 237 agreed tables are added to every training fold of the chooser (they are never
scored). Text layer, benchmark pages, mean of 3 splits (BRGM per split):

| | BRGM | ICDAR | FinTabNet |
|---|---|---|---|
| main, fallback on all tables | 0.894 (0.906, 0.884, 0.892) | 0.896 | 0.897 |
| **+ 237 agreed BRGM tables** | **0.900** (0.906, 0.892, 0.902) | 0.896 | 0.897 |
| + all 515 Docling tables | 0.894 | 0.895 | 0.897 |
| main, fallback (gate) | 0.890 | 0.884 | 0.895 |
| **+ 237 agreed BRGM tables** | **0.892** | 0.884 | 0.895 |
| Docling 2.154 | 0.919 | 0.895 | 0.796 |

Dev pages: BRGM 0.946 to 0.948 (all tables), the rest unchanged. This chooser is the new
default on the branch (`tablefind/tatr_choose_lgbm.txt`, trained on all benchmark and dev
tables plus the 237). Tables read with OCR keep their own models, so scans are unchanged.

## 2. Transformer fine-tuned on Docling's labels

Answer keys from Docling's HTML: words matched to its cells by text (as
`train/train_structure.py` does for HTML answer keys), cell boxes from the words, rows and
columns from the cells (`train/tatr_data.py silver`). 247 of the 551 Docling tables
matched well enough (at least 90% of the words). Fine-tuned on these (three copies) with
the FinTabNet training tables, 3 epochs on the laptop GPU (`out/ft/run3`, local).

| Transformer | alone, BRGM / ICDAR / FinTabNet | with the chooser, all tables (3 splits) |
|---|---|---|
| v1.1 as released | 0.868 / 0.894 / 0.864 | 0.894 / 0.896 / 0.897 |
| fine-tuned, synthetic + FinTabNet (earlier) | 0.861 / 0.875 / 0.908 | 0.879 / 0.892 / 0.912 |
| **fine-tuned, Docling-labelled BRGM + FinTabNet** | **0.892** / 0.882 / **0.911** | 0.891 / 0.893 / **0.917** |
| both transformers, the chooser picks among three | | 0.897 / 0.899 / 0.916 |

Dev pages, transformer alone: 0.947 / 0.956 / 0.882 as released; 0.952 / 0.954 / 0.923
fine-tuned.

* Real BRGM-style tables do what the synthetic ones could not: the transformer alone goes
  from 0.868 to 0.892 on BRGM. FinTabNet gains 0.05 alone, 0.02 with the chooser.
  ICDAR loses about 0.01 alone.
* With the chooser, BRGM is no better than the released model with the new chooser
  (0.891 against 0.900): the chooser was not retrained for this model's habits, and it
  picks our grid where the fine-tuned grid would be right.
* Running both transformers (2x the time on the tables where they run) is the best overall
  but by little.

The fine-tuned model is **not** the default (Arun's decision, 29 Nov): the released v1.1
model with the new chooser scores higher on BRGM and ICDAR, the datasets compared with
Docling. The fine-tuned model is kept locally (`out/ft/run3`, and on the local branch
`brgm-extra-finetuned`, which ships it as a 58 MB 16-bit model with choosers retrained for
it: out of fold, fallback on all tables, BRGM 0.892, ICDAR 0.891, FinTabNet 0.917). It
works with `TABLEFIND_TATR=out/ft/run3/tatr_ft.onnx`, but the choosers here are trained for
the released model.

## Speed

Unchanged: the chooser is the same size, and the transformer model the same size and speed.

## Honest reading

* The extra tables add 0.006 on BRGM through the chooser (0.894 to 0.900 with the fallback
  on all tables), and 0.024 to the transformer alone when it is fine-tuned on them. BRGM is
  still 0.019 behind Docling.
* More reports would help: 237 agreed tables from 29 reports is small, and they come mostly
  from a few long reports (RP-57352, RP-57488, RP-61758, RP-66346).
* The next step, if you want it: retrain the chooser for the fine-tuned transformer (needs
  its readings on the extra tables, about 5 minutes), and decide whether its weights can
  be shipped.
