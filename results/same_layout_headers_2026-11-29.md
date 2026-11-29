# Same-layout tables read alike, and the header area (29 Nov 2026)

Branch `same-layout`, built on main 1cf9b3e (chooser as a classifier). Same scoring as
results/better_chooser_2026-11-29.md: GriTS-Con F1, dev pages left out, out of fold
with every file of one BRGM report in the same fold, **mean of 3 fold splits**.

## 1. The header area

Two changes to our own grid, in `structure._join_header`, before cells are placed. The
header is the rows above the first row with a number (years like 2017 are not numbers here).

* **Join wrapped header lines** (`TABLEFIND_HEADER_JOIN=join`): a header row whose cells
  all sit under filled cells of the row above, with no numbers, is the second line of
  those labels ("Habitat de" over "fortune") and is joined to it. A group label over
  several columns keeps its row.
* **Drop a caption caught as the first row**: one text of more than 30 characters, no
  number, alone on the first row, above a row with at least two cells.

Our grid alone (no Table Transformer), benchmark pages (dev pages):

| | BRGM | ICDAR | FinTabNet |
|---|---|---|---|
| main | 0.851 (0.904) | 0.850 (0.949) | 0.888 (0.884) |
| join header lines | 0.855 (0.902) | 0.850 (0.940) | **0.875** (0.866) |
| join + drop caption row | 0.864 (0.902) | 0.853 (0.948) | 0.873 (0.865) |
| **drop caption row only (new default)** | **0.857** (0.904) | **0.854** (0.960) | 0.886 (0.883) |

Joining costs FinTabNet 0.013 (0.018 on its dev pages): FinTabNet's answer keys keep
"Year ended" and "December 31," as two rows. It is a difference in how the answer keys
are written, so the join stays off. The caption drop is on (`TABLEFIND_CAPTION_ROW=0`
turns it off).

## 2. Same-layout tables in one document read alike

Reports repeat a table layout (BRGM's liquefaction tables, Note_macro's 21 housing
tables). After the whole document is read, tables with the same number of columns and the
same first-row text form a group (251 of 1,471 tables are in a group of 2 or more), and
each text-layer table that has both readings decides between our grid and the Table
Transformer's on the mean of its own chooser output and its group's
(`tatr_select.share`, `SHARE = 0.5`). Only `TableFinder.find` on a whole document does
this; it needs the fallback on.

Grouping on the column count only (390 tables in groups) was a little worse.

## 3. Results with the fallback

Text layer, benchmark pages, mean of 3 fold splits (BRGM per split in brackets):

| | BRGM | ICDAR | FinTabNet |
|---|---|---|---|
| main, fallback | 0.888 | 0.885 | 0.895 |
| **new, fallback** | **0.890** (0.900, 0.881, 0.888) | 0.884 | 0.895 |
| main, fallback on all tables | 0.894 | 0.896 | 0.899 |
| new, fallback on all tables, no sharing | 0.894 (0.906, 0.884, 0.892) | 0.896 | 0.897 |
| **new, fallback on all tables, same-layout sharing** | **0.897** (0.906, 0.893, 0.893) | **0.897** | 0.897 |
| Docling 2.154 | 0.919 | 0.895 | 0.796 |

Dev pages (seed 0, all tables): main 0.947 / 0.974 / 0.910, new 0.947 / 0.974 / 0.909.

Scans are unchanged: tables read with OCR keep main's models and are not shared.

## Speed

Same as main: back to back on 100 text-layer pages with the fallback, main median 262 ms,
this branch 238 ms (the laptop was slower than in earlier runs, so these are higher than
the 152 ms reported before; the comparison is what counts).

## Honest reading

* Both ideas are small gains: BRGM +0.002 (gate) / +0.003 (all tables), ICDAR +0.001,
  FinTabNet -0.002 at most. Same-layout sharing mostly makes BRGM steadier across fold
  splits (0.893 to 0.906 instead of 0.884 to 0.906).
* The multi-line header gain we expected is mostly an annotation-style question:
  FinTabNet wants wrapped header lines as separate rows, BRGM and ICDAR mostly do not.
* BRGM stays 0.022 behind Docling. What is left there is mostly per-table choices the
  chooser gets wrong and tables where neither grid is right.
