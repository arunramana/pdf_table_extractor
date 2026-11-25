#!/bin/bash
ROOT=/c/coding/pdf_table_extractor; cd $ROOT
bash out/rot/run_digital_new.sh new3
for S in dev test; do rm -rf out/noise/$S/rot_new; done
rm -rf out/rot/real_new out/rot/scan_rotated_*_new*
bash out/rot/run_new_scan.sh
