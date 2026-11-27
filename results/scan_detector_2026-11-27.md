# Scan mode: find the tables from pixels first, then OCR only them (27 Nov 2026)

Branch `scan-detector`, built on main (with sideways-tables merged).
Run on Arun's Windows PC (16 cores, 8 workers, 1 OCR thread per worker; training on the RTX 4060).

## What changed

`words="scan"` used to OCR the whole page at 200 dpi, then find tables in the OCR words.
Two-stage scan mode (branch `scan-two-stage`) found tables by OCR'ing a 100-dpi copy first, and
lost tables doing it. Now stage 1 does no OCR at all:

1. **Stage 1: a table detector that reads pixels** (`tablefind/detect.py`, `table_pixels.onnx`,
   1.1M weights, 4.3 MB). The page is drawn at 72 dpi in gray. A small U-Net paints two maps at
   a quarter of that resolution: "inside a table" and "core of a table" (its box with a fifth cut
   from each side). Each core blob is one table. It is grown back over the inside map, so two
   tables that touch stay apart. The page and a quarter-turned copy are both run and averaged
   (test-time augmentation), which finds sideways tables much better (recall on sideways pages
   0.92 → 0.98). About 0.2 s a page on one core.
2. **Stage 2: OCR only the found areas** (`ocr.detect_views`). Each box is grown by 24 points
   plus 5% of its size, overlapping areas are merged, and each area is rendered at 200 dpi,
   straightened (its own tilt), turned upright if its text runs sideways or upside down, and read
   (`read_area`, as before). A page where the detector finds nothing gets no OCR at all.
3. **The table picker places the exact edges** from the OCR words, as before. In scan mode it
   also sees what the detector thinks of each candidate (`DET_FEATURES`: best IoU with a detector
   box, that box's score, the share of the candidate inside detector boxes, number of boxes),
   with its own rescorer (`rescorer_scan_lgbm.txt`). `TABLEFIND_DET_FEATURES=0` turns that off.

`TABLEFIND_SCAN=page` brings back the old one-pass scan mode.

### Training the detector (`train/train_detector.py`)

* Pages: the FinTabNet training split (4,000 pages). The dev pages were held out, so the settings
  could be chosen on them fairly. A second model trained on the dev pages too was no better on
  the test pages, so the first one ships.
* Each page is drawn once at 144 dpi. Every time it is used it goes through a random simulated
  scan: gray paper and ink, blur, tilt up to 3°, noise, dust, JPEG, sometimes 1-bit, sometimes
  scanned at lower dpi first. Some pages are turned a quarter or half turn, mirrored, or cut down
  to one table on its own page (as table crops are often shared). 30% stay clean.
* 40 epochs, about 35 minutes on the GPU. Validation box F1 (IoU ≥ 0.5) on held-out companies:
  0.90 clean, 0.90 on "poor" scans.
* How well stage 1 finds tables on the test pages (IoU ≥ 0.5 with the coarse box, before OCR):
  97% clean, 97% poor. The padded areas cover 98-99% of the answer-key tables.

## Bug found in the scan simulator (`bench/degrade.py`)

Two-stage mode made the simulator scan each page once and cut every render from it. The cache was
keyed on `id(doc)`. When a PDF was closed, Python could give the next PDF the same id, and that
PDF then got the previous PDF's scan. Now the key includes the file name, and a weak reference
checks it is the same document. Main's whole-page runs did not use that cache. **Two-stage's
simulated-scan numbers (results/two_stage_2026-11-24.md) were made with the bug**, so some of its
pages were read from the wrong image; they are quoted below as reported.

## Accuracy: GriTS-Con, 337 simulated-scan test pages, 425 tables (dev pages left out)

Each mode's table picker learns from its own runs: out-of-fold by document or company, pooled
over the four scanner presets (main: its own four runs too). "Raw" is detection F1.

| Preset | main | two-stage (reported) | new | new, raw F1 (main → new) |
|---|---|---|---|---|
| clean | 0.835 | 0.805 | 0.830 | 0.961 → 0.959 |
| good | 0.831 | 0.793 | 0.830 | 0.951 → 0.958 |
| typical | 0.820 | 0.774 | 0.817 | 0.956 → 0.957 |
| poor | 0.689 | 0.685 | **0.721** | 0.909 → 0.934 |

By dataset, poor: BRGM 0.716 → 0.709, FinTabNet 0.650 → 0.710, ICDAR 0.703 → 0.743.
With main's picker fold models (`--rescorer-from` main's clean run), main scores 0.827 / 0.821 /
0.814 / 0.694, a little lower than with its own pooled ones.

**Real scans** (lschiemanowski/scannedtables, 354 crops, shipped models):

| Set | Found main → new | GriTS-Con main → new | two-stage |
|---|---|---|---|
| real scans (212) | 0.981 → 0.976 | 0.645 → 0.641 | 0.601 |
| born-digital crops (142) | 0.986 → 0.979 | 0.772 → 0.769 | 0.759 |

**Sideways pages** (`data/rotated`, 40 pages per variant, GriTS-Con):

| Variant | clean main → new | typical main → new |
|---|---|---|
| turn0 (upright) | 0.844 → 0.865 | 0.823 → 0.843 |
| turn90 | 0.847 → 0.828 | 0.836 → 0.831 |
| turn180 | 0.847 → 0.840 | 0.831 → 0.812 |
| turn270 | 0.847 → 0.860 | 0.827 → 0.833 |
| landscape (/Rotate 90) | 0.847 → 0.830 | 0.824 → 0.849 |
| mixed (upright + sideways page side by side) | 0.716 → **0.830** | 0.701 → **0.808** |

Main is scored with main's clean picker as in results/sideways_tables_2026-11-25.md; new with its
own. The big gain is "mixed": the detector boxes the sideways table on its own, and its area is
then turned upright and read by itself.

## Speed: seconds per page, shipped API, no OCR cache

48 pages per row, 8 pages at a time (1 OCR thread each), medians. Same PC, same session.

| Input | main | two-stage | new |
|---|---|---|---|
| clean (drawn pages) | 16.9 | 14.4 | **8.6** |
| good (300-dpi scan) | 17.3 | 15.3 | **9.1** |
| typical (200-dpi scan) | 16.6 | 12.3 | **8.9** |
| real scans (table crops) | 12.6 | 15.1 | **9.4** |

About twice as fast as main on full pages: OCR is most of the time, and only table areas are
read now. Real-scan crops are mostly table, so the gain there is smaller.

## What was tried and not kept

* **The detector's own boxes as extra candidates.** The picker trusted them (their "IoU with a
  detector box" is 1 by construction) over the word-based boxes, and they are coarse. Content
  fell 0.03 to 0.06. Removed.
* **Rows-and-columns LightGBM models retrained on OCR words** (`train_structure.py --scan ...
  --scan-mix`: 10,119 tables, each from the text layer and from one simulated scan). Within ±0.002
  of the current models on every preset, so not shipped. The rows-and-columns step is mostly the
  structure net; retraining that on OCR words is the next thing to try.
* **The plain picker without detector features** (measured before the quarter-turn pass was added). About 0.005 lower on the simulated sets (0.832 /
  0.825 / 0.817 / 0.706 with main's fold models), the same on real scans.
* Lower detector thresholds (0.3, 0.2) found no more tables.

## Limits

* `words="auto"` on a scanned page still reads the whole page in one pass.
* The detector was trained on FinTabNet pages alone. ICDAR and BRGM styles come from the
  simulated scans only, and BRGM poor scans are 0.007 below main.
* A table the detector misses is lost: no words are read outside the found areas.

## Verdict

Keep it as the scan mode. It reads pages about twice as fast as main. Content matches main on
clean, good and typical scans, is 0.03 better on poor scans, and much better on pages with a
sideways table beside upright text. It is level on real scans.
