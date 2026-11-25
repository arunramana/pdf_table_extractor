#!/bin/bash
# scan-mode runs, main snapshot vs branch: simulated scans (dev+test), real crops, rotated sets
ROOT=/c/coding/pdf_table_extractor; cd $ROOT
export PYTHONIOENCODING=utf-8
for TAG in main new; do
  SRC=$ROOT; [ $TAG = main ] && SRC=$ROOT/out/rot/main_src
  SET=dev SRC=$SRC bash out/noise/run_sim.sh rot_$TAG
  SET=test SRC=$SRC bash out/noise/run_sim.sh rot_$TAG
  (cd $SRC && TABLEFIND_OCR_THREADS=1 TABLEFIND_OCR_CACHE=$ROOT/out/noise/ocrcache python bench/run_crops.py $ROOT/out/noise/scannedtables/manifest.jsonl --words scan --workers 8 --out $ROOT/out/rot/real_$TAG > $ROOT/out/rot/real_$TAG.md 2>&1)
  for S in rotated rotated_dev; do
    SC=""; [ $S = rotated_dev ] && SC="--dev-only"
    for P in clean typical; do
      D=$ROOT/out/rot/scan_${S}_${P}_$TAG
      (cd $SRC && TABLEFIND_WORDS=scan TABLEFIND_OCR_THREADS=1 TABLEFIND_OCR_CACHE=$ROOT/out/noise/ocrcache TABLEFIND_DEGRADE=$P \
        python bench/run_structure.py extract $ROOT/data/$S/manifest.jsonl --methods align_nn --workers 8 --out $D > $D.log 2>&1 && \
        python bench/run_structure.py score $D --dev-groups $ROOT/data/dev_groups.json $SC --rescorer-from $ROOT/out/noise/base/clean > $D.score 2>&1)
    done
  done
done
echo ALLDONE
