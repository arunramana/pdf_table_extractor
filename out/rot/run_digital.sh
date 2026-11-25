#!/bin/bash
# digital (text layer) runs: main snapshot vs branch, on the benchmark and the rotated sets
ROOT=/c/coding/pdf_table_extractor; cd $ROOT
export PYTHONIOENCODING=utf-8
for TAG in main new; do
  SRC=$ROOT; [ $TAG = main ] && SRC=$ROOT/out/rot/main_src
  D=$ROOT/out/rot/digital_$TAG
  (cd $SRC && python bench/run_structure.py extract $ROOT/data/manifest_struct.jsonl --methods align_nn --workers 12 --out $D > $D.log 2>&1 && \
   python bench/run_structure.py score $D --dev-groups $ROOT/data/dev_groups.json > $D.score 2>&1)
  for S in rotated rotated_dev; do
    D=$ROOT/out/rot/pdf_${S}_$TAG; SC=""; [ $S = rotated_dev ] && SC="--dev-only"
    (cd $SRC && python bench/run_structure.py extract $ROOT/data/$S/manifest.jsonl --methods align_nn --workers 12 --out $D > $D.log 2>&1 && \
     python bench/run_structure.py score $D --dev-groups $ROOT/data/dev_groups.json $SC --rescorer-from $ROOT/out/rot/digital_main > $D.score 2>&1)
  done
done
echo ALLDONE
