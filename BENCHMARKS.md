# Benchmarks

How well `tablefind` reads tables, how fast, and how that compares with Docling and the usual
lightweight tools. Every number below was measured on the code in this repository and can be
rerun with the commands at the end.

Measured 27-30 Nov 2026 on one Windows 11 laptop (Intel Core i7-13620H, 16 GB RAM, CPU only),
`tablefind` at main f90a59a, Docling 2.154.0 (docling-ibm-models 4.0.5) with CPU-only PyTorch.
Docling 2.157.0 (8 Dec 2026) still uses the same TableFormer V1 table model by default, so these
Docling numbers stand for current default Docling.

## Summary

`tablefind` runs in three modes. The plain install reads every table with its own models; the
optional Table Transformer fallback (see [Modes](#modes)) adds Microsoft's TATR v1.1 on CPU
and keeps whichever grid a small model expects to score better.

| | tablefind, plain | tablefind, fallback on all tables | Docling 2.154 | Docling (paper, older version) |
|---|---:|---:|---:|---:|
| Table-BRGM, content score | 0.857 | 0.900 | **0.919** | 0.80 |
| ICDAR-2013, content score | 0.854 | **0.896** | 0.895 | 0.90 |
| FinTabNet, content score | 0.886 | **0.897** | 0.796 | – |
| Time per page, one CPU thread (median) | **0.07 s** | 0.67 s | 8.6 s | – |
| Time per page, Docling on 16 threads (median) | | | 3.3 s | – |
| Install size (fresh virtual environment) | **0.3 GB** | 0.3 GB + 116 MB model | 1.5 GB + models | – |

* **Accuracy:** with the fallback on all tables, `tablefind` is level with Docling on
  ICDAR-2013 and 0.10 ahead on FinTabNet's financial tables. BRGM is where Docling still leads:
  0.919 against 0.900, 0.019 ahead.
* **Speed:** on the same 100 pages, `tablefind` on one thread is about 13 times faster than
  Docling on one thread with the fallback on all tables, and about 120 times faster without it.
* **Size:** no PyTorch and no GPU at run time. The plain models ship in the package (under
  5 MB); the Table Transformer is a separate 116 MB ONNX file.

OCRia-nano-1.5 (LlamaIndex, 10 Dec 2026), a small CPU parser, was measured on the same pages
on another machine. It leads on ICDAR-2013 and trails on BRGM and FinTabNet. See
[Compared with OCRia-nano](#compared-with-ocria-nano).

The paper's Docling column is what the benchmark paper reported (an older Docling). Docling has
improved since: on the same pages and scoring code, Docling 2.154 scores 0.12 higher on BRGM.

## What is measured

**Data.** The benchmark from [Marijanić et al., November 2025](https://arxiv.org/abs/2511.16134)
([data and code on Zenodo](https://doi.org/10.5281/zenodo.20486310)) for Table-BRGM (French and
English geology reports) and ICDAR-2013 (EU and US government reports), and a random sample of
800 pages from the FinTabNet test split (annual reports of US companies). Details:
[`data/README.md`](data/README.md).

**Pages used for tuning are left out.** About a sixth of the documents (`data/dev_groups.json`,
whole documents, or whole companies for FinTabNet) were used to choose settings while building
`tablefind`. Every score here is on the rest:

| Dataset | Pages | Tables |
|---|---:|---:|
| Table-BRGM | 215 | 307 |
| ICDAR-2013 | 117 | 141 |
| FinTabNet | 616 | 746 |

**Scoring** is the paper's own code, unchanged (`bench/paper_metrics/`). On each page, found
tables and answer-key tables are paired (Hungarian method on box overlap). A pair counts if the
boxes overlap by IoU ≥ 0.5, weighted by how well the table's cells match; unpaired tables count
as misses or false finds. The result is an F1 score from 0 to 1:

* **Raw:** finding the tables only (no cell check).
* **GriTS-Top:** the grid shape (rows, columns, merged cells).
* **GriTS-Con** (the "content score" above): the text in each cell, in the right place.
* **TEDS:** tree edit distance between the HTML tables.

All tools read the PDF's text layer (no OCR). Docling runs with its table-structure model
(TableFormer) on and OCR off; its tables are exported with `export_to_html`, and the scorer
drops their captions as the paper does.

## Modes

| Mode | How to turn it on | BRGM | ICDAR | FinTabNet | Median per page |
|---|---|---:|---:|---:|---:|
| Plain (default) | | 0.857 | 0.854 | 0.886 | 70 ms |
| Fallback on unsure tables | `fallback=True`, `--fallback`, `TABLEFIND_FALLBACK=1` | 0.892 | 0.884 | 0.895 | 147 ms |
| Fallback on all tables | `fallback="all"`, `--fallback all`, `TABLEFIND_FALLBACK=all` | **0.900** | **0.896** | **0.897** | 670 ms |
| Docling 2.154 | | 0.919 | 0.895 | 0.796 | 8,555 ms |

GriTS-Con, benchmark pages. The fallback needs the Table Transformer file: make it once with
`train/export_tatr.py` (needs PyTorch and transformers) and put it at
`~/.cache/tablefind/tatr_structure.onnx`, or point `TABLEFIND_TATR` at it.

How the fallback decides, all LightGBM models shipped in the package (0.3 MB each):

* a **gate** looks at how unsure our row and column models were and runs the transformer only
  where it expects a gain (about half the tables);
* a **chooser** compares our grid with the transformer's and keeps the one it expects to score
  better. It is a classifier, each table weighted by how much the choice changes its score,
  trained on the benchmark tables plus 237 tables from 29 public BRGM reports labelled by
  Docling (none of these reports is in the benchmark);
* tables with the same layout in one document (same column count and first row) share the
  choice.

**Scoring the fallback honestly.** The gate and chooser were trained on benchmark tables, so
their numbers above are out of fold: 5 folds by document, with every file of one BRGM report
in the same fold, and the **mean of 3 fold splits** (BRGM moves by up to 0.02 between splits
because one report family is about half of it). The plain-mode numbers use the same out-of-fold
table finder as before. Details: [results/transformer_fallback_2026-11-28.md](results/transformer_fallback_2026-11-28.md),
[results/better_chooser_2026-11-29.md](results/better_chooser_2026-11-29.md),
[results/same_layout_headers_2026-11-29.md](results/same_layout_headers_2026-11-29.md),
[results/brgm_extra_2026-11-29.md](results/brgm_extra_2026-11-29.md).

## Accuracy

GriTS-Con, benchmark pages:

| Dataset | tablefind, plain | tablefind, fallback on all | Docling 2.154 | PyMuPDF | Camelot (lattice) | pdfplumber |
|---|---:|---:|---:|---:|---:|---:|
| Table-BRGM | 0.857 | 0.900 | **0.919** | 0.670 | 0.720 | 0.672 |
| ICDAR-2013 | 0.854 | **0.896** | 0.895 | 0.542 | 0.626 | 0.497 |
| FinTabNet | 0.886 | **0.897** | 0.796 | 0.559 | 0.016 | 0.013 |

Camelot's lattice mode and pdfplumber need ruled tables, so they find almost nothing on
FinTabNet, whose tables have few or no lines.

All four scores, measured 28 Nov at main 12a30d6, before the stacked-value split, the caption
row drop and the fallback (only GriTS-Con was rerun since):

| Dataset | Tool | Raw | GriTS-Top | GriTS-Con | TEDS |
|---|---|---:|---:|---:|---:|
| Table-BRGM | tablefind | **0.990** | 0.906 | 0.822 | 0.764 |
| | Docling | 0.972 | **0.954** | **0.919** | **0.912** |
| ICDAR-2013 | tablefind | 0.946 | 0.913 | 0.852 | 0.825 |
| | Docling | **0.950** | **0.944** | **0.895** | **0.890** |
| FinTabNet | tablefind | **0.956** | 0.927 | **0.890** | **0.858** |
| | Docling | 0.954 | **0.947** | 0.796 | 0.802 |

Reading the table:

* Both tools find nearly every table (Raw 0.95 to 0.99). The difference is in reading them.
* Docling's grid shape is better everywhere (GriTS-Top). Its image model sees merged header
  cells and multi-line headers that `tablefind`, which works from word positions, sometimes reads
  as one row.
* On FinTabNet, Docling's cell text is worse than its grid shape suggests (0.947 shape, 0.796
  content). `tablefind` places the PDF's own words into cells, so its text matches the page.
* ICDAR-2013 for `tablefind` counts 139 tables, not 141. Two answer-key tables on one page
  (eu-015) have no cell answer key; the paper's scoring counts such a table as neither a hit nor
  a table once it is found. `tablefind` finds them and Docling does not.
* How `tablefind` picks its tables: a LightGBM model chooses among candidate boxes. To keep the
  score honest, each document is scored with a model trained without it (5 folds, by document,
  or by company for FinTabNet). The model shipped in the package was trained on all
  non-tuning pages.

## Speed

The same 100 benchmark pages (drawn at random with a fixed seed, tuning pages left out), one
page at a time, models loaded once, one untimed warm-up page. Each call opens the PDF and reads
one page (`TableFinder.find(pdf, [page])`; Docling's `convert(pdf, page_range=(p, p))`).

| | Median | Mean |
|---|---:|---:|
| tablefind, plain, 1 thread | **71 ms** | **137 ms** |
| tablefind, fallback on unsure tables, 1 thread | 147 ms | |
| tablefind, fallback on all tables, 1 thread | 670 ms | |
| Docling 2.154, 1 thread | 8,555 ms | 11,804 ms |
| Docling 2.154, 16 threads | 3,338 ms | 4,672 ms |

The fallback rows were measured back to back with the plain mode on the same 100 pages, on
the same laptop (29 Nov); its mean was not recorded in that run. The Table Transformer takes
about 0.8 s per table it runs on.

Because `tablefind` uses one core per page, processing many files in parallel scales with the
number of cores.

## Compared with OCRia-nano

[OCRia-nano-1.5](https://huggingface.co/llamaindex/OCRia-nano) (LlamaIndex, 32M parameters,
ONNX on CPU) runs inside LiteParse and also writes tables. It was run with LiteParse 2.23.3's
default settings on the same 948 pages, with the same scorer, and `tablefind` plain was rerun
next to it. Both ran on a Linux cloud machine (Intel Xeon @ 2.1 GHz), one core each, on 11 Dec
2026. Details: [results/ocria_nano_2026-12-11.md](results/ocria_nano_2026-12-11.md).

| | tablefind, plain | tablefind, fallback on all¹ | OCRia-nano-1.5 | Docling 2.154¹ |
|---|---:|---:|---:|---:|
| Table-BRGM, content score | 0.865 | 0.900 | 0.825 | **0.919** |
| ICDAR-2013, content score | 0.858 | 0.896 | **0.903** | 0.895 |
| FinTabNet, content score | 0.886 | **0.897** | 0.816 | 0.796 |
| Time per page, one core (median, same machine) | **54 ms** | | 214 ms | |

¹ From the tables above (the laptop).

OCRia-nano reads grouped headers well, which puts it ahead on ICDAR-2013. On BRGM and FinTabNet
it misses more tables (Raw 0.93 and 0.91, against 0.99 and 0.95) and sometimes merges two number
columns into one cell. Its weights are under a licence that is free for research and for
organisations under US$2M revenue, and not for products that compete with LlamaParse.

## Install size

A fresh virtual environment on Windows, Python 3.12, `pip install` of each tool (CPU-only
PyTorch for Docling):

| | Size | Packages |
|---|---:|---:|
| tablefind | 291 MB | 13 |
| Docling 2.154 | 1,488 MB | 111 |

An empty environment is 14 MB. Of `tablefind`'s size, 135 MB is SciPy, which LightGBM needs.
Docling also downloads its models on first use.

## Scanned pages

`tablefind` reads scans with OCR (RapidOCR, ONNX). A small pixel model finds the tables first,
then only those areas are read. Docling was not compared on scans (it was run with OCR off).

| | GriTS-Con | Seconds per page |
|---|---:|---:|
| Benchmark pages rendered and scanned in simulation, clean / typical / poor | 0.830 / 0.817 / 0.721 | about 9 |
| Real scans ([lschiemanowski/scannedtables](https://huggingface.co/datasets/lschiemanowski/scannedtables), 212 table crops) | 0.641 | about 9 |

With the fallback on (tables read with OCR keep their own gate and chooser), real scans score
0.670 and clean pictures of tables 0.792 ([results/better_chooser_2026-11-29.md](results/better_chooser_2026-11-29.md)).

From [results/scan_detector_2026-11-27.md](results/scan_detector_2026-11-27.md) and
[results/auto_scan_2026-11-27.md](results/auto_scan_2026-11-27.md) (8 pages at a time, one OCR
thread each).

## What `tablefind` still gets wrong

* BRGM: 0.019 behind Docling even with the fallback. The best of our grid and the
  transformer's per table, chosen with hindsight, would score 0.912 / 0.913 / 0.918; what is
  left is tables where the chooser picks wrong and tables where neither grid is right.
* Multi-line and grouped headers: a label over several columns, with each column's own label
  under it, is often read as one row. Docling's lead in grid shape (GriTS-Top) points here.
* Section rows ("Sex", "Race/Ethnicity") that ICDAR's answer keys span across the whole table;
  FinTabNet's answer keys do not, so this is partly a difference in annotation style.
* Missed tables: 7 of 141 on ICDAR-2013, among them ruled tables placed one above the other
  with no caption between them (eu-015, us-034).

## Tried and not kept

* Mixing our grid and the transformer's row by row: never beat picking one whole grid per table.
* A small language model correcting low-confidence OCR words: fixed words, but moved scores
  by under 0.002 and is slow.
* Fine-tuning the transformer on 6,000 synthetic French report tables: no gain on BRGM.
* Fine-tuning it on Docling-labelled BRGM tables: FinTabNet up to 0.917, BRGM and ICDAR
  slightly down; kept local.
* 1,681 more Docling-labelled BRGM tables for the chooser: within fold noise of the 237.
* Retraining the row and column models on those tables: BRGM −0.010 (they learn Docling's
  conventions, not the benchmark's).
* Preferring the tighter table box: +0.009 on ICDAR's test pages, −0.066 on its tuning pages.
* Joining wrapped header lines: −0.013 on FinTabNet, whose answer keys keep them as two rows.

Write-ups of each change, including what was tried and dropped, are in [`results/`](results/).

## Reproduce

Download the data as described in [`data/README.md`](data/README.md). Then:

```bash
pip install -r requirements-bench.txt
python bench/make_manifest.py data
python bench/make_structure_gt.py data/manifest.jsonl --out data/manifest_struct.jsonl

# tablefind and the lightweight tools (about 25 minutes; tablefind alone: --methods align_nn)
python bench/run_structure.py extract data/manifest_struct.jsonl --out results/struct
python bench/run_structure.py score results/struct --dev-groups data/dev_groups.json

# speed, same 100 pages as Docling's timing
OMP_NUM_THREADS=1 python bench/run_timing.py data/manifest_struct.jsonl --limit 100 \
    --exclude-groups data/dev_groups.json
```

Docling needs PyTorch, so give it its own environment. Accuracy, in four processes:

```bash
python -m venv .venv-docling
.venv-docling/Scripts/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv-docling/Scripts/pip install docling
for i in 0 1 2 3; do
  .venv-docling/Scripts/python bench/run_docling_structure.py data/manifest_struct.jsonl \
      --out results/docling --exclude-groups data/dev_groups.json --threads 2 --shard $i/4 &
done; wait
python bench/run_docling_structure.py data/manifest_struct.jsonl --out results/docling --merge
python bench/run_structure.py score results/docling --dev-groups data/dev_groups.json
```

Speed (`--threads 16` for the all-threads row; run nothing else at the same time):

```bash
.venv-docling/Scripts/python bench/run_docling_structure.py data/manifest_struct.jsonl \
    --out results/docling_speed --exclude-groups data/dev_groups.json --limit 100 --threads 1
```

OCRia-nano (LiteParse; pin to one core for the speed figure, `start /affinity 1` on Windows):

```bash
pip install liteparse && lit models pull ocria-nano
taskset -c 0 env OMP_NUM_THREADS=1 python bench/run_ocria_structure.py data/manifest_struct.jsonl \
    --out results/ocria --exclude-groups data/dev_groups.json
python bench/run_structure.py score results/ocria --dev-groups data/dev_groups.json
```

The fallback modes: run the extract step with `TABLEFIND_FALLBACK=1` or `TABLEFIND_FALLBACK=all`
for a working run. That uses the shipped gate and chooser, which were trained on these tables,
so it scores higher than the out-of-fold numbers above. The out-of-fold numbers come from
`train/experiments/tatr_eval_tables.py` (our grid and the transformer's on every final table) followed by
`train/experiments/brgm_extra_chooser.py` (3 fold splits).

On Linux or macOS, use `.venv-docling/bin/` instead of `.venv-docling/Scripts/`.
The LightGBM fold models can move a score by about 0.005 between runs that differ only in their
candidate boxes; the numbers above are from one run of the commands as written.
