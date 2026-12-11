# tablefind against OCRia-nano-1.5 (11 Dec 2026)

LlamaIndex's OCRia-nano (8.1M parameters on 23 Nov; 1.5 with 32M parameters on 10 Dec) is a
CPU document parser that runs on ONNX Runtime inside LiteParse and also writes tables. It is
the small CPU tool readers will compare `tablefind` with, so it was run on the same benchmark
pages and scored with the same code as `tablefind` and Docling.

## Setup

* **Pages:** the benchmark pages with the tuning documents left out (`data/dev_groups.json`):
  215 BRGM, 117 ICDAR-2013 and 616 FinTabNet pages, 948 in all.
* **Scoring:** the paper's code, unchanged (`bench/run_structure.py score`), as for every tool
  in BENCHMARKS.md.
* **OCRia-nano:** LiteParse 2.23.3 with OCRia-nano-1.5 (`lit models pull ocria-nano`),
  default settings, plus `extract_blocks=True` for the table boxes. LiteParse reads the PDF's
  text layer and only OCRs pages without one, so like the other tools it worked from the PDFs'
  own text. Each table is the HTML LiteParse writes into its Markdown: an HTML table with
  `colspan`/`rowspan` where there are spanning cells, otherwise a pipe table converted cell for
  cell. Inline styling in cells (`<u>`, `**`) is dropped before scoring, as the answer keys
  have none. That changed no score by more than 0.008 (FinTabNet TEDS). Script:
  `bench/run_ocria_structure.py`.
* **tablefind:** main at 0962f28, plain mode (no Table Transformer fallback), rerun on the same
  machine.
* **Machine:** a Linux cloud container (Intel Xeon @ 2.1 GHz, 4 vCPUs). For the speed figures
  each process was pinned to one core (`taskset -c 0`, `OMP_NUM_THREADS=1`, LiteParse
  `num_workers=1`), on the same 100 pages as Docling's timing, one page per call.

## Results

GriTS-Con (cell content), benchmark pages:

| Dataset | tablefind plain | tablefind fallback on all¹ | OCRia-nano-1.5 | Docling 2.154¹ |
|---|---:|---:|---:|---:|
| Table-BRGM | 0.865 | 0.900 | 0.825 | **0.919** |
| ICDAR-2013 | 0.858 | 0.896 | **0.903** | 0.895 |
| FinTabNet | 0.886 | **0.897** | 0.816 | 0.796 |

¹ From BENCHMARKS.md (the Windows laptop, 27-30 Nov). The tablefind plain numbers here are
within 0.008 of BENCHMARKS.md's (0.857 / 0.854 / 0.886), which is about the fold-model noise.

All four scores:

| Dataset | Tool | Tables | Raw | GriTS-Top | GriTS-Con | TEDS |
|---|---|---:|---:|---:|---:|---:|
| Table-BRGM | tablefind plain | 307 | **0.992** | **0.945** | **0.865** | **0.819** |
| | OCRia-nano-1.5 | 307 | 0.928 | 0.869 | 0.825 | 0.791 |
| ICDAR-2013 | tablefind plain | 139 | **0.946** | 0.918 | 0.858 | 0.831 |
| | OCRia-nano-1.5 | 141 | 0.943 | **0.933** | **0.903** | **0.895** |
| FinTabNet | tablefind plain | 746 | **0.954** | **0.922** | **0.886** | **0.853** |
| | OCRia-nano-1.5 | 746 | 0.912 | 0.893 | 0.816 | 0.799 |

(ICDAR counts 139 tables for tablefind and 141 for OCRia-nano: two answer-key tables on eu-015
have no cell answer key, and the scorer drops such a table once it is found. tablefind finds
them; OCRia-nano does not.)

Time per page, the same 100 pages, one core, same machine:

| | Median | Mean |
|---|---:|---:|
| tablefind plain | **54 ms** | **93 ms** |
| OCRia-nano-1.5 (LiteParse) | 214 ms | 353 ms |

Over all 948 pages OCRia-nano's median was 213 ms. On this machine tablefind is about 4 times
faster per page. LlamaIndex reports 426 ms a page on one core for OCRia-nano-1; that figure
includes OCR, which these born-digital pages do not need.

## Reading the results

* **ICDAR-2013:** OCRia-nano is the best of all the tools measured: 0.903 against 0.896
  (tablefind with the fallback) and 0.895 (Docling). It reads grouped headers and spanning
  cells better than tablefind's plain mode (GriTS-Top 0.933 against 0.918).
* **BRGM and FinTabNet:** OCRia-nano misses or misplaces more tables (Raw 0.93 and 0.91,
  against 0.99 and 0.95) and reads the tables it finds less well. On FinTabNet its grid shape is
  close to tablefind's (0.893 against 0.922) but its cell content is further behind (0.816
  against 0.886). Two patterns account for most of the 29 FinTabNet tables where content is
  0.25 or more below shape:
  * two adjacent number columns merged into one cell (`$ 73.79 $ 56.74`);
  * section rows ("Year ended December 31, 2018") written as one cell spanning the table, where
    FinTabNet's answer keys keep them as a first cell plus empty cells. That second pattern is
    an annotation-style difference that costs tablefind too on ICDAR.
* **Speed:** tablefind plain is about 4 times faster on one core. With the Table Transformer
  fallback on all tables (670 ms median on the laptop), tablefind is slower than OCRia-nano.
  The fallback on unsure tables only (147 ms on the laptop) is in between.
* **Licence:** OCRia-nano's weights are under the OCRia-nano Model License (modified Open
  RAIL-M). It is free for research, evaluation and benchmarking, including publishing the
  results, and for commercial use under US$2M revenue. It is not free for any product that
  competes with LlamaParse. LiteParse itself is Apache 2.0. tablefind is MIT.

## For the announcement

Don't claim tablefind beats OCRia-nano across the board: it doesn't on ICDAR-2013. A fair
summary:

> On the same pages and scorer, OCRia-nano-1.5 leads on ICDAR-2013 (0.903 against tablefind's
> 0.858 plain, 0.896 with the fallback), and tablefind leads on Table-BRGM (0.865 / 0.900
> against 0.825) and FinTabNet (0.886 / 0.897 against 0.816). tablefind's plain mode is about 4
> times faster per page on one core (54 ms against 214 ms) and MIT licensed.

## Reproduce

```bash
pip install liteparse            # 2.23.3 was used
lit models pull ocria-nano       # OCRia-nano-1.5
taskset -c 0 env OMP_NUM_THREADS=1 python bench/run_ocria_structure.py data/manifest_struct.jsonl \
    --out results/ocria --exclude-groups data/dev_groups.json
python bench/run_structure.py score results/ocria --dev-groups data/dev_groups.json
```

Pages are shuffled with the same seed as `bench/run_timing.py`, so the first 100 results are the
timing pages. Run `bench/run_ocria_structure.py ... --limit 100` for timing alone.
