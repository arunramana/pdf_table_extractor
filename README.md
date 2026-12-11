<div align="center">

# tablefind

**Pull tables out of PDFs on one CPU core in ~70 ms a page. MIT licensed, no PyTorch, scored against Docling on public benchmarks.**

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
![CPU only](https://img.shields.io/badge/runs%20on-CPU%20only-orange.svg)
![No PyTorch](https://img.shields.io/badge/PyTorch-not%20needed-lightgrey.svg)

</div>

`tablefind` finds the tables in a PDF and gives you their rows and columns as
Python lists, HTML or JSON. It reads the PDF's own words and drawn lines, so
born-digital pages need no rendering at all, and it falls back to OCR for
scanned pages.

- **Accurate:** with the optional Table Transformer fallback, 0.897 on FinTabNet's financial tables (Docling 2.154: 0.796) and 0.896 on ICDAR-2013 (Docling 2.154: 0.895). Docling still leads on BRGM: 0.919 against tablefind's 0.900.
- **Fast:** about 70 ms a page on one CPU core for PDFs with a text layer, over 100 times faster than Docling 2.154 on the same pages; 0.67 s a page with the fallback on every table, still about 13 times faster.
- **Light:** four small dependencies (numpy, onnxruntime, LightGBM, pypdfium2) and under 5 MB of models.
- **Handles the awkward cases:** scans, pictures of tables, sideways and upside-down pages.
- **MIT licensed,** so you can use it at work.

<p align="center">
  <img src="docs/charts/1_speed.png" width="49%" alt="tablefind reads 845 pages a minute on one CPU core against Docling's 7, and 1,111 against OCRia-nano's 280">
  <img src="docs/charts/2_accuracy.png" width="49%" alt="Average table accuracy over three benchmarks: tablefind 0.898, Docling 0.870, OCRia-nano 0.848">
</p>

## Quick start

```bash
pip install git+https://github.com/arunramana/pdf_table_extractor
```

```python
from tablefind import find_tables

for t in find_tables("report.pdf"):
    print(t.page, t.rows)   # [['Region', 'Q1', 'Q2', ...], ['North', '303', '404', ...], ...]
    html = t.html           # <table><tr><td>Region</td>...
```

Or from the command line:

```bash
tablefind report.pdf                       # list the tables
tablefind report.pdf --out out --render    # save JSON, HTML and a PNG of each table
tablefind scan.pdf --words scan            # read every page from pixels (OCR)
```

<table>
<tr><th>In the PDF</th><th>What you get</th></tr>
<tr>
<td><img src="examples/sample_p1_t1.png" width="330" alt="A table of sales by region and quarter"></td>
<td>

```python
[['Region',  'Q1',    'Q2',    'Q3',    'Q4'],
 ['North',   '303',   '404',   '505',   '606'],
 ['South',   '606',   '808',   '1,010', '1,212'],
 ['East',    '909',   '1,212', '1,515', '1,818'],
 ['West',    '1,212', '1,616', '2,020', '2,424'],
 ['Central', '1,515', '2,020', '2,525', '3,030']]
```

</td>
</tr>
</table>

## Accuracy

Content score (GriTS-Con, 0 to 1, higher is better) on the public benchmark
from [this November 2025 paper](https://arxiv.org/abs/2511.16134), with
answer-key pages used for tuning left out. Docling 2.154 was run on the same pages
and scored with the same code, measured 27-30 Nov 2026 (Docling 2.157, released 8 Dec 2026,
still uses the same TableFormer V1 table model by default):

| Dataset | Tables | tablefind | tablefind + fallback on all tables | Docling 2.154 | Docling in the paper (older version) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Table-BRGM | 307 | 0.857 | 0.900 | **0.919** | 0.80 |
| ICDAR-2013 | 141 | 0.854 | **0.896** | 0.895 | 0.90 |
| FinTabNet | 746 | 0.886 | **0.897** | 0.796 | – |

BRGM is the one set where Docling is still ahead (0.919 against 0.900 with the fallback). On
ICDAR-2013 the two are level, and on FinTabNet tablefind leads.

<p align="center">
  <img src="docs/charts/3_accuracy_by_benchmark.png" width="49%" alt="Accuracy by benchmark: FinTabNet tablefind 0.90, Docling 0.80, OCRia-nano 0.82; ICDAR-2013 0.90, 0.90, 0.90; BRGM 0.90, 0.92, 0.82">
  <img src="docs/charts/4_vs_python_tools.png" width="49%" alt="Average accuracy: tablefind 0.87, PyMuPDF 0.59, Camelot 0.45, pdfplumber 0.39">
</p>

<sub>Accuracy charts: tablefind with the fallback on all tables (charts 2 and 3) and plain mode (chart 4). Speed: plain mode, each pair timed on one machine.</sub>

Median time per page on one CPU thread: tablefind 0.07 s, with the fallback on all tables
0.67 s, Docling 2.154 8.6 s. Fallback scores are out of fold (mean of 3 fold splits), since its
small models were trained on benchmark tables.
Method, all scores, speed, install size and how to rerun everything:
[BENCHMARKS.md](BENCHMARKS.md). Write-ups of each change, including what was
tried and dropped, are in [`results/`](results/).

## Options

| | |
| --- | --- |
| `words="auto"` (default) | Use the PDF's text layer; OCR pictures of tables, and read scanned pages as `words="scan"` does. |
| `words="pdf"` | Text layer only, never OCR. |
| `words="image"` | Find tables as usual, then read each table's cells from the rendered image (for PDFs with a garbled text layer). |
| `words="scan"` | Ignore the text layer and read from pixels: a small net finds the tables first, and only those areas are OCR'd (about twice as fast as reading the whole page). |
| `scan="page"` | On scanned pages, OCR the whole page instead of only the tables the net finds. |
| `pages=[1, 3]` | Only these pages. |
| `ocr_engine="tesseract"` | Use an installed Tesseract instead of RapidOCR. |
| `ocr_threads=1` | OCR threads (default 0, every core). |
| `fallback=True` | Also run Microsoft's Table Transformer on tables whose rows and columns look unsure, and keep its grid when a small model expects it to be better (about 0.15 s a page). `fallback="all"` runs it on every table (about 0.7 s a page, most accurate). Needs the model file, see below. |

Each table also has `t.box` (x0, top, x1, bottom in points), `t.score`,
`t.source` (`"pdf"` or `"image"`) and `t.rotation` (0, 90, 180 or 270 when
the table was turned). To process many files, create one
`tablefind.TableFinder()` and call `.find(pdf)` on it so the models load
only once.

Optional extras:

```bash
pip install "tablefind[ocr] @ git+https://github.com/arunramana/pdf_table_extractor"     # scanned pages (RapidOCR on onnxruntime)
pip install "tablefind[render] @ git+https://github.com/arunramana/pdf_table_extractor"  # save PNG crops of tables
```

Scanned pages take a few seconds each, almost all of it OCR.

The Table Transformer for `fallback` (116 MB) is not in the package: make it once with
`python train/export_tatr.py tatr_structure.onnx` (needs PyTorch and transformers), then put
it at `~/.cache/tablefind/tatr_structure.onnx`, or pass its path as `TableFinder(tatr_model=...)`
(`--tatr-model` on the command line, or the `TABLEFIND_TATR` environment variable).

## How it works

```mermaid
flowchart LR
    A[PDF page] --> B[Words and drawn lines<br/>read with pdfium]
    A -. scanned page .-> O[Render and OCR] --> B
    B --> C[Aligned text rows]
    B --> D[Small U-Net<br/>table map]
    C --> E[LightGBM picks<br/>the tables]
    D --> E
    E --> F[Rows, columns<br/>and spans]
```

Two cheap guessers propose table areas: one lines up text rows and scores how
much a grid explains them, the other is a 470 KB ONNX net that marks table
areas on a coarse map of the page. A LightGBM model picks the real tables from
both, and a second step splits each into rows, columns and merged cells. Text
that runs sideways or upside down is read in a view of the page turned
upright. In scan mode, a third small net (4 MB ONNX) finds the tables from the
page's pixels before any OCR, so only the table areas are read
([results](results/scan_detector_2026-11-27.md)).

<details>
<summary><b>Reproduce the benchmark</b></summary>

Download the data as described in [`data/README.md`](data/README.md), then:

```bash
pip install -r requirements-bench.txt
python bench/make_manifest.py data
python bench/make_structure_gt.py data/manifest.jsonl --out data/manifest_struct.jsonl
python bench/run_structure.py extract data/manifest_struct.jsonl --out results/struct
python bench/run_structure.py score results/struct --dev-groups data/dev_groups.json
```

</details>

<details>
<summary><b>Development</b></summary>

```bash
python -m pytest tests          # quick checks, no benchmark data needed
```

Before changing code, record a snapshot; after, compare (exact by default):

```bash
python bench/snapshot.py record data/manifest_struct.jsonl results/snap_before.pkl
python bench/snapshot.py compare results/snap_before.pkl results/snap_after.pkl
```

Retraining: `train/train_nn.py` (the net, needs `requirements-train.txt`) and
`train/train_rescorer.py` (the LightGBM rescorer).

Tested on Windows 11 with Python 3.12 and 3.13, numpy 1.26 and 2.x.

</details>

## License

[MIT](LICENSE)
