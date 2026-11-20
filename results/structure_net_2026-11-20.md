# Rows and columns v4: a small net trained on PubTables-1M (20 Nov 2026)

Branch `structure-net` (on the PC, not pushed, not merged), built on main
91fab7b (structure-v3 merged). Same benchmark and paper scoring as before:
1,179 pages, dev pages left out. Tests pass (6/6).

## What was added
* **`tablefind/structure_net.py` + `structure_net.onnx` (567 KB, 139k
  parameters).** The net never looks at pixels. Each table's PDF words are
  drawn as filled boxes on a small canvas (channels: all words, numbers, left
  word edges, right word edges), scaled so a text line is 6 px high. 2-D
  convs at 1/2 and 1/4 scale, then each axis is squeezed to a profile and 1-D
  convs read the row and column rhythm. Output: for every x, "is this the gap
  between two columns?", and for every y, "between two rows?".
* **Training data: PubTables-1M** (Hugging Face `bsmock/pubtables-1m`),
  structure labels plus the per-table word boxes; no images needed. 303k
  tables from the train split (a fixed 40% sample), 2k val tables to pick the
  checkpoint. The test split was never read. None of the benchmark datasets
  are in PubTables-1M. Labels: the whitespace band between the last word of
  one row (column) and the first word of the next, ignoring spanning cells.
* **Augmentation** for differences between PDF readers and publishers:
  scale jitter, taller/shorter word boxes, and "justified" cell lines (words
  spread across their column), because ICDAR's justified text first read as
  extra columns.
* **Training:** 1 epoch, 9.5k steps of 32 tables, CPU only (4 cores, about
  2.3 h). `train/prep_pubtables.py`, `train/train_structure_net.py`.
  Held-out PubTables val: row-break F1 0.985, column-gap F1 0.976, 76% of
  tables with every break exact.
* **Blend (new default, `method="blend"`).** The net and the two LightGBM
  models vote: a column gap or row break is kept when the mean of the two
  probabilities is >= 0.5. `method="net"` and `method="learned"` remain.
  If onnxruntime or the model file is missing, it falls back to "learned".

## Results (F1 weighted by structure, dev pages left out)

| Dataset | Method | Raw | GriTS-Top | GriTS-Con | TEDS |
|---|---|---|---|---|---|
| FinTabNet | v3 LightGBM | 0.955 | 0.918 | 0.876 | 0.842 |
| FinTabNet | net alone | 0.955 | 0.871 | 0.812 | 0.760 |
| FinTabNet | **blend (default)** | 0.955 | 0.914 | 0.872 | 0.836 |
| ICDAR | v3 LightGBM | 0.925 | 0.860 | 0.785 | 0.752 |
| ICDAR | net alone | 0.925 | 0.831 | 0.720 | 0.665 |
| ICDAR | **blend (default)** | 0.925 | 0.867 | 0.791 | 0.761 |
| BRGM | v3 LightGBM | 0.967 | 0.804 | 0.697 | 0.630 |
| BRGM | net alone | 0.967 | 0.894 | **0.817** | **0.783** |
| BRGM | **blend (default)** | 0.967 | 0.863 | 0.768 | 0.713 |

Docling (paper): ICDAR content 0.90; BRGM 0.80.

The v3 rows were re-run in the cloud container (Linux, Python 3.13), so they
differ from the PC numbers in structure_v3 by up to 0.007.

### Choosing the blend weight (dev pages only)
Sum of GriTS-Con over the three datasets' dev pages (39 BRGM, 207 FinTabNet,
15 ICDAR tables):

| Net weight | 0 (LightGBM) | 0.5 | 0.6 | 0.7 | 1 (net) | rules-gated 0.8/0.4 | 0.7/0.5 |
|---|---|---|---|---|---|---|---|
| Dev sum | 2.637 | **2.659** | 2.617 | 2.570 | 2.514 | 2.642 | 2.642 |

0.5 is the default. On the benchmark pages a heavier net weight would score
BRGM higher (0.807 at 0.7) and FinTabNet and ICDAR lower; that was not used
to choose.

## Speed
Rows and columns: median 3.8 ms per candidate (v3: 1.8 ms), 1 core, same
container. The net itself is about 1 to 2 ms on a typical table; the blend
also runs both LightGBM models. Pages: median 59 ms with the hybrid finder.

## Honest reading
* **BRGM:** the net alone reaches 0.817 content, above Docling's 0.80. This
  is the clearest win: the Word-made BRGM tables wrap text in cells, and the
  net reads row breaks from the rhythm of the whole table much better than
  the pair-by-pair LightGBM model (net rows alone: +0.09).
* **FinTabNet and ICDAR:** the net alone is worse (-0.06 each). LightGBM was
  trained on FinTabNet itself, and ICDAR's European reports differ from
  PubTables' scientific tables. The blend keeps them level (-0.004, +0.006)
  while BRGM gains +0.07.
* **One set of weights for all** means BRGM gets half of what the net alone
  can do. The dev pages are small (15 ICDAR tables), so finer tuning would
  just fit noise.
* An earlier checkpoint (3k steps) scored ICDAR 0.755 with the net alone,
  the final one 0.720: longer training fits PubTables' style more closely.

## What would move ICDAR next
* Fine-tune the net on FinTabNet's training pages (word boxes from the PDFs,
  already on the PC) mixed with PubTables, so it learns both styles.
* Feed the drawn rules to the net: PubTables gives no rules without its
  page images, so this net is words only.
* Spanning cells and header rows are still rules-based; PubTables labels
  both, so a third output head is the natural next step.
