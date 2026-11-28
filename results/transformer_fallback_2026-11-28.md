# Table Transformer fallback and language-model word fill-in (28 Nov 2026)

Branch `transformer-fallback`, built on main 21aef63. Both steps are optional and off by
default (`TableFinder(fallback=True, fill_words=True)`, `--fallback`, `--fill-words`, or
TABLEFIND_FALLBACK=1 / TABLEFIND_FILL=1). Without them, and without their model files,
tablefind behaves exactly as on main. Run on Arun's Windows PC, CPU only.

## What was built

1. **Table Transformer fallback** (`tablefind/tatr.py`). Microsoft's TATR v1.1 structure
   model (`microsoft/table-transformer-structure-recognition-v1.1-all`, 116 MB), exported
   once to ONNX (`train/export_tatr.py`, matches PyTorch to 1e-5). It sees a render of the
   table (longest side 1,000 px) and returns rows, columns and spanning cells. The words
   are still the page's own, as tablefind cleans them (leaders dropped, captions trimmed),
   placed by their centres. About 0.7 s per table on one thread.
2. **When to use it** (`tablefind/tatr_select.py`, two LightGBM models, 0.3 MB each).
   * a *gate* that looks only at our own reading: how unsure the row and column models
     were (probabilities near 0.5) and the grid's shape. Only when it expects a gain does
     the Table Transformer run at all (about half the tables);
   * a *chooser* that adds the Table Transformer's grid and how well the two readings
     agree, and keeps the one it expects to score better.
   Both were trained on the text-layer benchmark tables to predict the GriTS-Con gain.
3. **Language-model fill-in** (`tablefind/fillin.py`). On scanned pages, each OCR word read
   with confidence below 0.9 (up to 20 per table, least sure first) is checked by
   Qwen2.5-0.5B (int8 ONNX, 512 MB, CPU), which reads the table text so far and the rest of
   the line. Candidates are spellings close to what OCR read: common OCR confusions and
   the model's own guesses, at most a third of the characters changed. A new spelling is
   kept only if the model prefers it by 2 nats plus 1 per changed character.
   **Numbers keep their digits**: no digit is changed, added or dropped; decimal points and
   thousands separators stay where they are (the model flipped "12.845" and "12,845" on
   the dev scans); a letter may become the digit it looks like inside a number ("2O17" to
   "2017"), and a leading S may become $. Digits inside words ("EC8") stay too.
   The OCR word confidence is now kept on each `Word` (`Word.conf`).

## Results: text layer (GriTS-Con F1, dev pages left out)

The gate and chooser are scored out of fold: 5 folds by document, with every file of the
same BRGM report (RP-61170-FR is in 9 files, two of them the same report) in one fold.
Without that, BRGM looked 0.01 better than it is.

| | BRGM | ICDAR | FinTabNet |
|---|---|---|---|
| main | 0.816 | 0.849 | 0.888 |
| Table Transformer on every table | 0.868 | 0.894 | 0.864 |
| **fallback (gate + chooser, TATR runs on 48% of tables)** | **0.859** | **0.886** | **0.896** |
| fallback, TATR on every table, chooser decides | 0.856 | 0.893 | 0.897 |
| best of the two per table (upper bound) | 0.890 | 0.913 | 0.908 |
| Docling 2.154 (BENCHMARKS.md) | 0.919 | 0.895 | 0.796 |

(main is 0.816 / 0.849 / 0.888 here and 0.822 / 0.852 / 0.890 in BENCHMARKS.md: this
uses `out/rot/digital_main` for the table finder's out-of-fold rescorer, as the ICDAR
reports did; the write-up used own folds.)

Dev pages (not used to choose anything here): main 0.904 / 0.946 / 0.883, fallback
0.938 / 0.954 / 0.906.

## Results: scans

**Simulated scans** (benchmark pages rendered and degraded, 337 test pages, GriTS-Con F1,
gate and chooser out of fold as above):

| Preset | main BRGM / FinTabNet / ICDAR | + fallback | + fallback + fill-in |
|---|---|---|---|
| clean | 0.786 / 0.866 / 0.806 | 0.828 / 0.880 / 0.852 | same |
| good | 0.786 / 0.856 / 0.825 | 0.825 / 0.873 / 0.856 | same |
| typical | 0.771 / 0.846 / 0.808 | 0.812 / 0.857 / 0.841 | same |
| poor | 0.687 / 0.710 / 0.758 | 0.715 / 0.706 / 0.774 | same |

The fill-in changed 36 to 243 words per preset. More tables got better than worse (poor:
81 better, 30 worse), but every score moved by under 0.002, at every margin tried (1 to
8 nats; dev pages gave the same picture).

**Real scans** (lschiemanowski/scannedtables, `bench/run_crops.py --words auto`):

| | main | + fallback | + fallback + fill-in |
|---|---|---|---|
| scanned (212) | 0.641 | **0.658** | 0.658 (32 crops better, 8 worse, +0.0006) |
| clean pictures (142) | 0.769 | **0.794** | 0.794 |

## Speed

Text layer, the 100 pages of BENCHMARKS.md, one process, one thread:
main median 69 ms / mean 78 ms; with the fallback median 246 ms / mean 356 ms.
Scans: the fallback adds about 0.7 s per table it runs on; the fill-in adds about 5 to 9 s
per scanned table (4 s median on poor scans), since the language model reads the whole table.

## Model files (not in the package)

* Table Transformer: `train/export_tatr.py out.onnx` (needs torch, transformers, timm), then
  put it at `~/.cache/tablefind/tatr_structure.onnx` or set TABLEFIND_TATR.
* Language model: `model_int8.onnx` and `tokenizer.json` from onnx-community/Qwen2.5-0.5B,
  passed through `train/lm_keep_last.py` (logits for the last positions only: 2x faster),
  in `~/.cache/tablefind/lm/` or TABLEFIND_LM. Needs `pip install tokenizers`.

## Honest reading

* The Table Transformer fallback is a clear gain everywhere except poor scans of financial
  tables: BRGM +0.04, ICDAR +0.04, FinTabNet +0.01 on the text layer, similar on simulated
  scans, +0.017 / +0.025 on real scans. It costs about 3 to 4 times the time per page and a
  116 MB model, still about 35 times faster than Docling on one thread (median 0.25 s against 8.6 s).
* ICDAR is now within 0.01 of Docling; BRGM is still 0.06 behind.
* The chooser leaves a lot on the table (best-of is 0.03 higher on BRGM); a better chooser,
  or mixing the two grids row by row, is the next step there.
* The language-model fill-in works as designed (it fixes words like "Iucome", "S166.40") but
  does not move the scores: OCR errors in low-confidence words are a small share of what
  GriTS-Con loses on scans. It is slow, so it stays off by default. I would not ship it as
  is.
* The gate and chooser were trained on the benchmark's own tables (out of fold for the
  numbers above); the shipped models are trained on all of them.
