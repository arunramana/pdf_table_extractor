# Wrapped cells in scan mode (24 Nov 2026)

Branch `wrapped-cells`, built on main (ocr-noise-boxes merged). Scores are GriTS-Con.
Run on Arun's Windows PC with the OCR cache, 8 workers, the same way as
`ocr_noise_2026-11-23.md`; simulated scans are scored with the same rescorer
(`--rescorer-from out/noise/base/clean`), so only the rows and columns differ.

## The problem

In scan mode a word's box is as tall as its line's ink. A line with descenders (g, p, y)
is taller than one without, and a line of digits is shorter still. So the gap between two
wrapped lines of one cell changes from line to line (2.5 to 5.7 pt in one table, all at
the same line spacing), and the row models read the bigger gaps as row breaks. The models
were trained on text-layer words, which are all one font size tall, sitting on the baseline.

## The fix

1. **Baseline and ink height in OCR** (`tablefind/ocr.py`, `_baseline`). For each OCR line,
   the baseline is the bottom of the densest pixel rows of its ink band (only descenders
   reach below it). The ink above the baseline is followed up through any row with ink, so
   thin ascenders are counted. Each OCR `Word` now carries `base` and `asc`.
   On clean renders of the dev pages the baseline matches the text layer's to within 1% of
   the font size, and the ink height is 0.72 font sizes (0.72 on "poor" scans too).
2. **Font-size boxes for rows and columns** (`tablefind/structure_learned.py`, `_font_boxes`).
   After the table's lines are grouped (from the ink boxes, so no lines are joined), each
   OCR word is given the text layer's box: one font size tall, ending 0.2 font sizes below
   its line's median baseline. The font size is the table's median ink height / 0.72.
   Words from the text layer are not touched, so digital PDFs are unchanged.
   `TABLEFIND_FONT_BOXES=0` turns it off.

Finding the tables is not changed: it still uses the ink boxes.

## Results

**Real scans and clean pictures** (lschiemanowski/scannedtables, as before):

| Set | Crops | GriTS-Top main → new | GriTS-Con main → new |
|---|---|---|---|
| clean pictures (born-digital crops) | 142 | 0.881 → 0.886 | **0.757 → 0.772** |
| real scans | 212 | 0.778 → 0.814 | **0.608 → 0.643** |

The clean pictures win back 0.015 of the 0.026 lost in ocr-noise-boxes (old main: 0.783).
Real scans gain another 0.035.

**Simulated scans**, benchmark pages (dev pages left out), weighted over 425 tables:

| Preset | BRGM | FinTabNet | ICDAR | All |
|---|---|---|---|---|
| clean | 0.784 → 0.803 | 0.866 → 0.866 | 0.790 → 0.797 | **0.814 → 0.823** |
| good | 0.775 → 0.810 | 0.832 → 0.834 | 0.782 → 0.797 | **0.797 → 0.814** |
| typical | 0.781 → 0.798 | 0.827 → 0.829 | 0.795 → 0.800 | **0.801 → 0.809** |
| poor | 0.715 → 0.704 | 0.655 → 0.654 | 0.709 → 0.713 | **0.693 → 0.690** |

Dev pages (used to choose between versions): clean 0.829 → 0.839, good 0.830 → 0.840,
typical 0.818 → 0.832, poor 0.706 → 0.709. Detection (Raw F1) is unchanged on every benchmark set. On the dev pages one ICDAR table
("good") is now cut shorter at the bottom when a footnote is trimmed off, and misses IoU 0.5.

**Digital PDFs** (text layer, `data/manifest_struct.jsonl`, dev pages left out): identical
to main. BRGM 0.797, FinTabNet 0.892, ICDAR 0.839.

## What was tried

* Per-word baselines instead of the line's median: "poor" scans lost 0.023, because a
  scan's leftover tilt (and an odd misread baseline) made lines taller and pushed
  neighbouring rows together.
* Ink height from the band only (no faint ascenders): font sizes came out 30% too small on
  tables with thin type, so their lines looked far apart (clean pictures 0.765).
* Baseline from the band's median row instead of its densest row: about the same on the dev
  pages, 0.013 worse on real scans.

## What is left

* Some clean pictures have wide line spacing inside cells (1.5 or more). The row models,
  trained on FinTabNet, still split those cells. They would on a digital PDF too.
* One clean picture scores 0 because its table is not found, and a few lose rows at the top
  to detection; that is not a rows-and-columns issue.

## How it was run

```
bash out/wrap/run_all.sh          # main snapshot and branch: simulated scans (dev, test) and digital PDFs
bash out/wrap/run_new.sh <tag>    # branch only: simulated scans and real crops
python out/wrap/cmp.py wrap_main <tag>
```
