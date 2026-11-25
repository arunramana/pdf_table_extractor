#!/bin/bash
ROOT=/c/coding/pdf_table_extractor; cd $ROOT
export PYTHONIOENCODING=utf-8
# rotated sets (now with turn0), text layer, main and branch
for TAG in main new; do
  SRC=$ROOT; [ $TAG = main ] && SRC=$ROOT/out/rot/main_src
  for S in rotated rotated_dev; do
    D=$ROOT/out/rot/pdf2_${S}_$TAG; SC=""; [ $S = rotated_dev ] && SC="--dev-only"
    (cd $SRC && python bench/run_structure.py extract $ROOT/data/$S/manifest.jsonl --methods align_nn --workers 12 --out $D > $D.log 2>&1 && \
     python bench/run_structure.py score $D --dev-groups $ROOT/data/dev_groups.json $SC --rescorer-from $ROOT/out/rot/digital_main > $D.score 2>&1)
  done
done
bash out/rot/run_scan.sh
