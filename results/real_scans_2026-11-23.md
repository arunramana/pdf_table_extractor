# Scan mode on degraded and real scans (23 Nov 2026)

Branch `scan-deskew`, built on main after merging `icdar-gap` and `render-ocr`.
Everything here uses `words="scan"`: the page is read only from pixels.
Scores are GriTS-Con (content), the same paper scoring as the earlier results.
Run in the cloud container (Linux, Python 3.13, 4 cores, 1 OCR thread per worker).

## 1. Simulated scans

**Pages.** I used 337 benchmark pages with 425 tables, with the dev pages left out:
all 117 ICDAR pages, plus 100 BRGM and 120 FinTabNet pages picked at random (seed 0).
The manifest is `data/scan_subset.jsonl`.

**Scanner model.** `bench/degrade.py` puts each rendered page through a print-and-scan
model and then hands it to OCR at 200 dpi, as before. The steps are scanner dpi, gray
paper and ink, blur, skew, noise and dust, then JPEG. Turn it on with
`TABLEFIND_DEGRADE=<preset>`.

| Preset | What it is |
|---|---|
| clean | the earlier "scan" setup (perfect render) |
| good | office scanner: 300 dpi, 0.5° tilt, light blur/noise, JPEG 85 |
| typical | 200 dpi, 1° tilt, blur, noise, dust, JPEG 70, gray paper |
| poor | 150 dpi, 2° tilt, more of everything, JPEG 50 |
| fax | 100 dpi, 1° tilt, black and white |
| skew2 / dpi100 / noise / blur | one factor at a time |

### Content score (GriTS-Con): before and after deskew

| Preset | ICDAR | BRGM | FinTabNet | ICDAR + deskew | BRGM + deskew | FinTabNet + deskew |
|---|---|---|---|---|---|---|
| clean | 0.781 | 0.754 | 0.855 | 0.781 | 0.759 | 0.858 |
| good | 0.673 | 0.481 | 0.669 | 0.744 | 0.695 | 0.820 |
| typical | 0.267 | 0.330 | 0.365 | 0.684 | 0.523 | 0.793 |
| poor | 0.085 | 0.215 | 0.144 | 0.552 | 0.427 | 0.563 |
| fax | 0.215 | 0.315 | 0.135 | – | – | – |

### One factor at a time (no deskew)

| Factor alone | ICDAR | BRGM | FinTabNet |
|---|---|---|---|
| none (clean) | 0.781 | 0.754 | 0.855 |
| 2° skew | 0.234 | 0.301 | 0.354 |
| 2° skew + deskew | 0.775 | 0.738 | 0.843 |
| gray paper, noise, dust, JPEG 50 | 0.693 | 0.546 | 0.780 |
| blur (radius 1.5 px) | 0.775 | 0.717 | 0.810 |
| 100 dpi | 0.784 | 0.741 | 0.847 |

Detection (Raw F1) held up much better than content. It stayed between 0.90 and 0.96 for
"good", and between 0.62 and 0.75 for "poor" and "fax" (FinTabNet lowest).

### Where the accuracy goes

* **Tilt is the main loss.** OCR still reads the words correctly. But on a page tilted by
  1° or more, a row drifts by a line height or more across a wide table, so the
  rows-and-columns step merges neighbouring rows ("UK Belgium/Lux" in one cell).
  2° alone cuts content by about 0.5.
* **Low resolution alone costs nothing.** 100 dpi scores the same as 200 dpi.
  Blur alone costs little.
* **Gray paper, noise and dust cost 0.08 to 0.2.** Noise pixels stretch the ink-based word
  boxes, so neighbouring lines touch. BRGM is hit hardest because its tables are dense.
* **The losses stack.** On "typical", content falls by 0.4 to 0.5, much more than any one
  factor costs.

### Fix: deskew (in this branch)

`tablefind.ocr.deskew` estimates the tilt from the sharpest row-ink profile. It searches
±3° in 0.1° steps on a 4x smaller image, which takes about 0.1 s a page. It then turns the
page straight before OCR. It runs on whole-page OCR (`words="scan"`, and scanned pages
under `auto`). Pages tilted by less than 0.15° are left alone.

* On clean pages it changes nothing (0.781 / 0.759 / 0.858, against 0.781 / 0.754 / 0.855).
* It recovers almost all of a pure tilt, and most of "good" and "typical".
* On "poor", what remains is noise and faded ink.

## 2. Real scans

**Data.** The test and validation splits of the Hugging Face dataset
`lschiemanowski/scannedtables` hold table crops from 215 public documents. Each crop is
marked `scanned` or `born_digital` and has an HTML transcription. I used:

* all 212 single-table **scanned** crops, from 10 documents (books and government
  reports from the 1880s to the 1980s);
* 142 **born-digital** crops picked at random, as a control with the same kind of labels.

`bench/prep_scannedtables.py` puts each crop on a Letter-size page. `bench/run_crops.py`
scores the shipped `find_tables(words="scan")` against each crop's one table.

| Set | Crops | Found | GriTS-Top | GriTS-Con | s / crop |
|---|---|---|---|---|---|
| born-digital crops | 142 | 1.000 | 0.901 | 0.784 | 6.1 |
| **real scans** | 212 | 0.995 | 0.702 | **0.512** | 10.5 |
| real scans + deskew | 212 | 0.986 | 0.693 | 0.505 | 9.8 |

* **Real scans lose about 0.27 content** against born-digital crops scored the same way.
  The loss is mostly structure: Topology falls from 0.90 to 0.70.
* The loss is not even across documents. The three old books (around 1880 to 1900, with
  dot leaders, old type and tight rows) make up 163 of the 212 crops and score 0.41 to 0.53.
  Most of the 20th-century US government reports score 0.63 to 0.90.
* **Deskew does not help here.** About 72% of these crops are already straighter than
  0.15°, because the archives straightened them. The rest are bent or warped rather than
  evenly tilted. With deskew, 24 crops got better, 21 got worse and 167 stayed the same.
* **Caveat:** these labels were written by a vision model and not checked by a person.
  That affects both rows of the table equally, so compare the gap, not the absolute
  numbers.

## Bottom line

| Input | Content (GriTS-Con) |
|---|---|
| text layer (pdf mode), full benchmark | 0.84 / 0.80 / 0.89 |
| clean render, scan mode | 0.78 / 0.75 / 0.86 |
| typical office scan, scan mode | 0.27 / 0.33 / 0.37 |
| typical office scan, scan mode + deskew | 0.68 / 0.52 / 0.79 |
| real archive scans (crops, other labels) | 0.51 (born-digital control 0.78) |

## Next

* Make line boxes robust to noise. Measure the line's ink band by its row profile instead of
  its outermost ink pixel. On one ICDAR page this took "typical" from 0.34 to 0.85, but it
  needs tuning on the dev pages, because a first version cost 0.1 on clean pages.
* Look at why the old books lose structure (dot leaders and wrapped row labels), using the
  validation crops.
