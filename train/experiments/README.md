# Table Transformer experiments

Scripts behind the fallback write-ups in `results/` (transformer_fallback,
brgm_extra, grid_mix). They are kept to rerun those numbers, not as part of
training the shipped models, and they are not tested. Each one finds the
repository from its own location; run them from anywhere.

| Script | What it does | Write-up |
| --- | --- | --- |
| `tatr_eval_tables.py RUN_DIR REF_DIR OUT.pkl` | Our grid and the transformer's on every final table of a benchmark run, both scored | transformer_fallback |
| `tatr_eval_mix.py RUN_DIR REF_DIR OUT.pkl` | As above, plus grids that mix our rows and columns with the transformer's | grid_mix |
| `tatr_same_layout_eval.py PKL [BASE]` | Chooser shared across same-layout tables in a document | transformer_fallback |
| `brgm_extra_find_pages.py [DIR]` | Which pages of the extra BRGM reports have tables | brgm_extra |
| `brgm_extra_agree.py OUT.pkl` | Our grid and the transformer's on those tables, scored against Docling | brgm_extra |
| `brgm_extra_chooser.py BENCH.pkl AGREE.pkl [save]` | Chooser trained with the extra BRGM tables; scores it out of fold. With `save` it writes `tablefind/tatr_choose_lgbm.txt` | brgm_extra |

Both `brgm_extra_chooser.py save` and `../train_tatr_select.py MIX.pkl save`
write `tablefind/tatr_choose_lgbm.txt`; the later run wins. Which of the two made
the shipped file is not recorded.

Not in the repository: the script that wrote `tablefind/tatr_gate_ocr_lgbm.txt`
and `tablefind/tatr_choose_ocr_lgbm.txt` (the gate and chooser for OCR'd
tables). No script here or in `train/` writes them, so they cannot be retrained
as they are.
