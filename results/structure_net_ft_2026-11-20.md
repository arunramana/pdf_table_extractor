# Rows and columns v5: net fine-tuned on FinTabNet (20 Nov 2026)

Branch `structure-net-ft` (on the PC, not pushed, not merged), built on main
a005baf (structure-net merged). Same benchmark and paper scoring as before:
1,179 pages, dev pages left out. Tests pass (6/6).

## What changed
* **New training data: FinTabNet's training split** (the 4,000 pages already
  in data/fintabnet_train; the benchmark uses FinTabNet's test split).
  `train/prep_fintabnet.py` reads every page with our own PDF reader, exactly
  as at run time, matches each word to its answer-key cell by FinTabNet's
  cell boxes, and stores the same row and column bands as the PubTables-1M
  prep. 4,932 of 4,975 tables usable.
* **Fine-tuning** from the PubTables-1M net: 1 epoch over 60k PubTables-1M
  tables plus the FinTabNet tables repeated 6 times (90k tables, 2.8k
  steps, learning rate 5e-4, about 45 min on 4 CPU cores). The last
  checkpoint is shipped (`--keep-last`). Same size: 139k parameters, 567 KB.
  PubTables val after fine-tuning: row-break F1 0.986, column-gap F1 0.971
  (before: 0.985, 0.976), so it did not forget PubTables.
* The blend weight was re-checked on the dev pages only and stays at 0.5.
  Nothing else changed.

## Results (GriTS-Con, F1 weighted by structure, dev pages left out)

| Dataset | v3 LightGBM | Blend before (main) | **Blend now (default)** | Net alone before | Net alone now | Docling |
|---|---|---|---|---|---|---|
| BRGM | 0.697 | 0.768 | **0.776** | 0.817 | 0.810 | 0.80 |
| ICDAR | 0.785 | 0.791 | **0.792** | 0.720 | 0.720 | 0.90 |
| FinTabNet | 0.876 | 0.872 | **0.882** | 0.812 | 0.846 | – |

TEDS for the new default: BRGM 0.722, ICDAR 0.761, FinTabNet 0.848.

### Choosing the blend weight (dev pages only)
Sum of GriTS-Con over the three datasets' dev pages:

| | Blend 0.5 (main) | Fine-tuned, blend 0.5 | Fine-tuned, blend 0.7 | Fine-tuned, net alone |
|---|---|---|---|---|
| Dev sum | 2.659 | **2.665** | 2.624 | 2.550 |

## Speed
Rows and columns: median 3.6 ms per candidate (main: 3.8 ms; v3 1.8 ms).

## Honest reading
* **FinTabNet:** the net alone went from 0.812 to 0.846, and the blend now
  beats v3 for the first time (0.882 vs 0.876).
* **BRGM:** small gain for the blend (+0.008); still below Docling unless the
  net is used alone (0.810).
* **ICDAR did not move** (+0.001). FinTabNet's financial statements did not
  teach the net what ICDAR's European reports need (justified text, long
  wrapped labels). The gap to Docling is still 0.11.

## What would move ICDAR next
* Training pages that look like ICDAR: the ICDAR-2013 competition's own
  practice set (separate from the competition test set the benchmark uses),
  or other government-report tables with answer keys.
* Feed drawn rules to the net (about half of ICDAR's tables have rules).
* Learn spanning header cells, which the rules handle today.
