# Benchmarks

How well `tablefind` reads tables, how fast, and how that compares with Docling and the usual
lightweight tools. Every number below was measured on the code in this repository and can be
rerun with the commands at the end.

Measured 27-28 Nov 2026 on one Windows 11 laptop (Intel Core i7-13620H, 16 GB RAM, CPU only),
`tablefind` at main 12a30d6, Docling 2.154.0 (docling-ibm-models 4.0.5) with CPU-only PyTorch.

## Summary

| | tablefind | Docling (today) | Docling (paper) |
|---|---:|---:|---:|
| Table-BRGM, content score | 0.822 | **0.919** | 0.80 |
| ICDAR-2013, content score | 0.852 | **0.895** | 0.90 |
| FinTabNet, content score | **0.890** | 0.796 | – |
| Time per page, one CPU thread (median) | **0.07 s** | 8.6 s | – |
| Time per page, Docling on 16 threads (median) | | 3.3 s | – |
| Install size (fresh virtual environment) | **0.3 GB** | 1.5 GB + models | – |

* **Accuracy:** current Docling is more accurate on BRGM (by 0.10) and ICDAR-2013 (by 0.04).
  `tablefind` is more accurate on FinTabNet's financial tables (by 0.09).
* **Speed:** on the same 100 pages, `tablefind` on one thread is about 120 times faster than
  Docling on one thread, and about 47 times faster than Docling using all 16 threads.
* **Size:** no PyTorch and no GPU. The models ship in the package (under 5 MB).

The paper's Docling column is what the benchmark paper reported (an older Docling). Docling has
improved since: on the same pages and scoring code, today's Docling scores 0.12 higher on BRGM.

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

## Accuracy

GriTS-Con, benchmark pages:

| Dataset | tablefind | Docling | PyMuPDF | Camelot (lattice) | pdfplumber |
|---|---:|---:|---:|---:|---:|
| Table-BRGM | 0.822 | **0.919** | 0.670 | 0.720 | 0.672 |
| ICDAR-2013 | 0.852 | **0.895** | 0.542 | 0.626 | 0.497 |
| FinTabNet | **0.890** | 0.796 | 0.559 | 0.016 | 0.013 |

Camelot's lattice mode and pdfplumber need ruled tables, so they find almost nothing on
FinTabNet, whose tables have few or no lines.

All four scores:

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
| tablefind, 1 thread | **71 ms** | **137 ms** |
| Docling, 1 thread | 8,555 ms | 11,804 ms |
| Docling, 16 threads | 3,338 ms | 4,672 ms |

Because `tablefind` uses one core per page, processing many files in parallel scales with the
number of cores.

## Install size

A fresh virtual environment on Windows, Python 3.12, `pip install` of each tool (CPU-only
PyTorch for Docling):

| | Size | Packages |
|---|---:|---:|
| tablefind | 291 MB | 13 |
| Docling | 1,488 MB | 111 |

An empty environment is 14 MB. Of `tablefind`'s size, 135 MB is SciPy, which LightGBM needs.
Docling also downloads its models on first use.

## Scanned pages

`tablefind` reads scans with OCR (RapidOCR, ONNX). A small pixel model finds the tables first,
then only those areas are read. Docling was not compared on scans (it was run with OCR off).

| | GriTS-Con | Seconds per page |
|---|---:|---:|
| Benchmark pages rendered and scanned in simulation, clean / typical / poor | 0.830 / 0.817 / 0.721 | about 9 |
| Real scans ([lschiemanowski/scannedtables](https://huggingface.co/datasets/lschiemanowski/scannedtables), 212 table crops) | 0.641 | about 9 |

From [results/scan_detector_2026-11-27.md](results/scan_detector_2026-11-27.md) and
[results/auto_scan_2026-11-27.md](results/auto_scan_2026-11-27.md) (8 pages at a time, one OCR
thread each).

## What `tablefind` still gets wrong

* Multi-line and grouped headers: a label over several columns, with each column's own label
  under it, is often read as one row. Docling's lead in grid shape (GriTS-Top) points here.
* Section rows ("Sex", "Race/Ethnicity") that ICDAR's answer keys span across the whole table;
  FinTabNet's answer keys do not, so this is partly a difference in annotation style.
* Missed tables: 7 of 141 on ICDAR-2013, among them ruled tables placed one above the other
  with no caption between them (eu-015, us-034).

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

On Linux or macOS, use `.venv-docling/bin/` instead of `.venv-docling/Scripts/`.
The LightGBM fold models can move a score by about 0.005 between runs that differ only in their
candidate boxes; the numbers above are from one run of the commands as written.
