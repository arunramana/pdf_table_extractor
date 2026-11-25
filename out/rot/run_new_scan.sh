#!/bin/bash
# branch: simulated scans (dev+test), real crops, rotated scans (test, clean+typical); then main rotated typical
ROOT=/c/coding/pdf_table_extractor; cd $ROOT
export PYTHONIOENCODING=utf-8
SET=dev bash out/noise/run_sim.sh rot_new
SET=test bash out/noise/run_sim.sh rot_new
TABLEFIND_OCR_THREADS=1 TABLEFIND_OCR_CACHE=$ROOT/out/noise/ocrcache python bench/run_crops.py out/noise/scannedtables/manifest.jsonl --words scan --workers 8 --out out/rot/real_new > out/rot/real_new.md 2>&1
for X in "clean new" "typical new"; do
  set -- $X; P=$1; TAG=$2
  SRC=$ROOT; [ $TAG = main ] && SRC=$ROOT/out/rot/main_src
  D=$ROOT/out/rot/scan_rotated_${P}_$TAG
  (cd $SRC && TABLEFIND_WORDS=scan TABLEFIND_OCR_THREADS=1 TABLEFIND_OCR_CACHE=$ROOT/out/noise/ocrcache TABLEFIND_DEGRADE=$P \
    python bench/run_structure.py extract $ROOT/data/rotated/manifest.jsonl --methods align_nn --workers 8 --out $D > $D.log 2>&1 && \
    python bench/run_structure.py score $D --dev-groups $ROOT/data/dev_groups.json --rescorer-from $ROOT/out/noise/base/clean > $D.score 2>&1)
done
echo ALLDONE
