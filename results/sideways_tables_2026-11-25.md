# Sideways and upside-down tables (25 Nov 2026)

Branch `sideways-tables`, built on main (wrapped-cells merged). Scores are GriTS-Con
(content) unless said otherwise; "main" is a snapshot of main run the same way.

## The problem

The extractor read text only left to right. A landscape table printed on a portrait
page (text running up the page), a page scanned sideways or upside down, or one table
set sideways on an upright page came out as garbage: single letters in the text layer,
misread lines from OCR. Nine benchmark pages (seven BRGM, two ICDAR) are landscape
pages like that, and the answer key for them was also wrong (below).

## The fix

A **view** is the page turned by a quarter turn (or two, or three) so its text is
upright (`tablefind/orient.py`). Tables are found and read in the view, as on any
upright page, and their boxes are turned back onto the page. `Table.rotation` says how
far the table was turned (0, 90, 180 or 270 degrees counter-clockwise); boxes stay in
the page's own frame like every other box. The command line prints the turn and saves
PNG crops upright.

* **Text layer** (`loader.load_views`): each character's matrix says which way it
  runs. Words are built in their own direction (pdfium lists upside-down text in a
  jumble, so those characters are put in order by position). The main view is the
  page's main direction. Text in another direction gets a view of its own when it forms
  a block of 25+ words that is not among the page's own words (a sideways table, half a
  page). Smaller groups, such as turned column headings inside an upright table, stay
  in the main view, read in their own direction.
* **Images and scans** (`ocr.read_area`, `ocr.text_turn`): after OCR, line boxes that
  are taller than wide (at least twice as many as the wide ones) mean the page runs up
  or down. Whether it is upside down is decided by OCR's own recognition confidence on
  the 12 largest lines, read both ways. RapidOCR's text-direction classifier alone was
  not reliable on digits: it flipped an upright "poor" scan. The classifier now only
  screens pages: the recogniser check runs when 25%+ of its votes say upside down. A
  turned page is OCR'd again upright. A group of 12+ sideways lines on an upright scan
  that reads better turned and gives 25+ words is read as its own view.
* **Which view a table belongs to** (`pipeline.wrong_way`): a candidate box whose text
  is mostly in another direction than its view's is dropped, because it is read in
  that direction's view instead. All views' candidates are pooled for the rescorer and
  the overlap check, so the shipped API and the benchmark choose the same way.
* `TABLEFIND_TURNS=0` turns the OCR direction checks off.

### Answer-key fix

`bench/make_manifest.py` scaled the boxes of /Rotate pages with the page's width and
height swapped, so the nine landscape pages had wrong answer boxes. The boxes are now
read on the page as shown and turned into the page's own frame. The local manifests
were patched in place (backups `data/*.jsonl.bak_rot`). Main was re-run against the
fixed answer key for every comparison below.

## New test set: rotated pages

`bench/make_rotated.py` draws 40 benchmark pages from `data/scan_subset.jsonl` (test)
and 16 from `data/scan_dev.jsonl` (dev) again, six ways: `turn0` (redrawn, not turned:
the yardstick), `turn90`, `turn180`, `turn270` (content turned, no /Rotate),
`landscape` (turned 90 degrees with /Rotate 90, as reports print landscape tables) and
`mixed` (an upright page with another page turned sideways beside it). The script
checks that the words inside each moved answer box are those of the source box.
Test set: 240 pages, 364 tables.

**Text layer** (test pages):

| Variant | main | branch |
|---|---|---|
| turn0 (upright) | 0.856 | **0.872** |
| turn90 | 0.002 | **0.872** |
| turn270 | 0.010 | **0.872** |
| landscape | 0.002 | **0.872** |
| turn180 | 0.148 | **0.833** |
| mixed | 0.136 | **0.809** |

Sideways pages now score exactly what their upright copy scores. Upside-down pages lose
a little to word order. Upright copies gain too: their turned headings are read as words.
Dev pages: turned 0.923 like upright, upside down 0.911, mixed 0.840.

**Scans** (test pages, OCR of the rendered page):

| Variant | clean: main | clean: branch | typical: branch |
|---|---|---|---|
| turn0 (upright) | 0.840 | 0.844 | 0.823 |
| turn90 | 0.005 | **0.847** | 0.836 |
| turn270 | 0.023 | **0.847** | 0.827 |
| landscape | 0.005 | **0.847** | 0.824 |
| turn180 | 0.026 | **0.847** | 0.831 |
| mixed | 0.243 | **0.716** | 0.701 |

Turned scans score like the upright copy, upside down included. Main was not run on the
"typical" rotated scans (it fails the clean ones already). Mixed scans lose more than mixed
text-layer pages: OCR's sideways groups are found from line boxes, which is rougher than
the characters' own direction.

## Nothing got worse elsewhere

**Digital PDFs** (text layer, `data/manifest_struct.jsonl`, dev pages left out, scored
with main's rescorer folds):

| Set | main | branch |
|---|---|---|
| BRGM (307 tables) | 0.795 | **0.818** |
| FinTabNet (746) | 0.891 | 0.892 |
| ICDAR (141) | 0.837 | 0.839 |

BRGM gains from its landscape pages and from turned column headings.

**Simulated scans**, benchmark pages (dev pages left out):

| Preset | BRGM | FinTabNet | ICDAR |
|---|---|---|---|
| clean | 0.804 → **0.818** | 0.866 → 0.866 | 0.797 → 0.795 |
| good | 0.812 → **0.838** | 0.834 → 0.834 | 0.797 → 0.791 |
| typical | 0.798 → **0.816** | 0.829 → 0.829 | 0.806 → 0.797 |
| poor | 0.705 → **0.718** | 0.654 → 0.654 | 0.713 → 0.710 |

Only pages that are sideways (or have a sideways block) give different output; every
upright page reads exactly as on main. The ICDAR loss is one landscape page (eu-015) with
two and three tables side by side: it is now read upright, but the side-by-side
tables are found as one, which costs precision. Main found nothing there. Dev pages:
equal or better in all four presets (BRGM +0.012 to +0.022).

**Real scans** (lschiemanowski/scannedtables crops): clean pictures 0.772 → 0.772, real
scans 0.643 → 0.645 (one sideways scan 0.00 → 0.45; one crop with a turned block of
text 0.63 → 0.59).

Upside-down check on upright pages: 430 benchmark pages under clean, typical and poor
simulated scans; none was turned by mistake. The pages that were turned are the BRGM
pages whose content really is sideways.

## Speed

The PC's CPU ran throttled (about 30% of normal speed) for most of this work, so run
times are not comparable with main's earlier runs. In a direct check with OCR cached,
the direction checks cost the classifier on up to 20 line crops per page (about 0.8 s
on the throttled CPU, against about 2 s for building the page's words and rules). With
OCR running, which is about 10 s per page normally, that is a few percent. Sideways
pages are OCR'd twice.

## What is left

* Side-by-side tables on a landscape page are found as one (eu-015); that is a
  detection limit, not a direction one.
* Upside-down text-layer pages lose about 0.04 to word order.
* In scans, small sideways groups (turned column headings) are left as OCR read them.
* Tesseract (`ocr_engine="tesseract"`) does not check directions; the checks use
  RapidOCR's models.

## How it was run

```
python bench/make_rotated.py data/scan_subset.jsonl data/rotated --n 40
python bench/make_rotated.py data/scan_dev.jsonl data/rotated_dev --n 16
bash out/rot/run_digital.sh             # main snapshot (out/rot/main_src) and branch, text layer
bash out/rot/run_digital_new.sh <tag>   # branch only, scored with main's rescorer folds
bash out/rot/run_scan.sh                # main: simulated scans, real crops, rotated scans
bash out/rot/run_new_scan.sh            # branch: the same
python out/rot/audit_turns.py clean typical poor   # direction checks on upright scans
```
