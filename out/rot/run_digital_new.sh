#!/bin/bash
# branch only: digital benchmark and rotated sets (text layer), scored with main's rescorer folds
ROOT=/c/coding/pdf_table_extractor; cd $ROOT
export PYTHONIOENCODING=utf-8
TAG=${1:-new}
D=$ROOT/out/rot/digital_$TAG
python bench/run_structure.py extract data/manifest_struct.jsonl --methods align_nn --workers ${WK:-12} --out $D > $D.log 2>&1 && \
python bench/run_structure.py score $D --dev-groups data/dev_groups.json --rescorer-from out/rot/digital_main > $D.score 2>&1
for S in rotated rotated_dev; do
  D=$ROOT/out/rot/pdf_${S}_$TAG; SC=""; [ $S = rotated_dev ] && SC="--dev-only"
  python bench/run_structure.py extract data/$S/manifest.jsonl --methods align_nn --workers ${WK:-12} --out $D > $D.log 2>&1 && \
  python bench/run_structure.py score $D --dev-groups data/dev_groups.json $SC --rescorer-from out/rot/digital_main > $D.score 2>&1
done
echo ALLDONE
