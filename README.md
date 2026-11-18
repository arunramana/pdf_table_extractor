# tablefind

Find tables in born-digital PDFs and read their rows and columns, using the
PDF's own words and drawn lines. No PyTorch, no GPU: a 470 KB ONNX net, a
LightGBM rescorer and plain Python. MIT licence.

## Install

```
pip install .            # or: pip install -r requirements.txt  (exact tested versions)
pip install ".[render]"  # + pillow, to save PNG crops of the tables
```

Python 3.10 or newer. Tested on Windows 11 with Python 3.12 and 3.13, numpy
1.26 and 2.x.

## Use

```python
from tablefind import find_tables

for t in find_tables("report.pdf"):          # pages=[1, 3] for some pages
    print(t.page, t.box, round(t.score, 2))  # box: (x0, top, x1, bottom) in points
    print(t.rows)                            # [["Revenue", "1,234", ...], ...]
    html = t.html                            # <table><tr><td>...</td>...</table>
```

`find_tables(pdf, method="nn")` skips the LightGBM rescorer and uses the net's
boxes alone. To keep the models loaded across many files, make one
`tablefind.TableFinder()` and call `.find(pdf)` on it.

Command line:

```
python -m tablefind report.pdf                     # list the tables
python -m tablefind report.pdf --out out --render  # + JSON, HTML and PNG per table
```

## How it works

1. `loader.py` reads words and drawn rules with pdfium (no rendering).
2. `align.py` lines up text rows with Needleman-Wunsch and scores runs by
   how many bits a grid saves (MDL); drawn rules are grouped in `layout.py`.
3. `nn.py` paints a coarse layout map of the page and a small U-Net marks
   table areas; blobs are snapped to exact word and rule edges.
4. `pipeline.py` pools both kinds of candidates; the LightGBM rescorer
   (`rescorer_lgbm.txt`) picks the tables.
5. `structure.py` turns each table into rows, columns and colspans.

## Benchmark

See `results/structure_2026-11-18.md`. To reproduce, download the data as
described in `data/README.md`, then:

```
pip install -r requirements-bench.txt
python bench/make_manifest.py data
python bench/make_structure_gt.py data/manifest.jsonl --out data/manifest_struct.jsonl
python bench/run_structure.py extract data/manifest_struct.jsonl --out results/struct
python bench/run_structure.py score results/struct --dev-groups data/dev_groups.json
```

Before changing code, record a snapshot; after, compare (exact by default):

```
python bench/snapshot.py record data/manifest_struct.jsonl results/snap_before.pkl
python bench/snapshot.py compare results/snap_before.pkl results/snap_after.pkl
python -m pytest tests          # quick checks, no benchmark data needed
```

Retraining: `train/train_nn.py` (the net, needs `requirements-train.txt`)
and `train/train_rescorer.py` (the LightGBM rescorer).
