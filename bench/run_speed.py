"""Time the shipped API, one page at a time, with no OCR cache.

    TABLEFIND_OCR_THREADS=1 [TABLEFIND_DEGRADE=typical] \
        python bench/run_speed.py data/scan_subset.jsonl --words scan --pages 64 --workers 8

Pages are taken evenly from the manifest. Each worker loads the models once
and runs one untimed page first. Prints seconds per page (median, mean) and
writes nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

_TF = None


def _one(job):
    global _TF
    pdf, page, words = job
    import pypdfium2 as pdfium
    from tablefind import TableFinder
    if _TF is None:
        os.environ.pop("TABLEFIND_OCR_CACHE", None)
        if os.environ.get("TABLEFIND_DEGRADE"):
            import degrade
            degrade.install()
        _TF = TableFinder(words=words)
        d = pdfium.PdfDocument(pdf)
        _TF.find(d, pages=[page])          # warm-up, not timed
        d.close()
    d = pdfium.PdfDocument(pdf)
    d._tf_name = Path(pdf).name
    t = time.perf_counter()
    n = len(_TF.find(d, pages=[page]))
    sec = time.perf_counter() - t
    d.close()
    return sec, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--words", default="scan")
    ap.add_argument("--pages", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    base = Path(a.manifest).resolve().parent
    rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8") if l.strip()]
    step = max(1, len(rows) // a.pages)
    rows = rows[::step][: a.pages]
    jobs = [(str((base / r["pdf"]).resolve()), r.get("page", 1), a.words) for r in rows]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_one, jobs, chunksize=1))
    secs = [s for s, _ in res]
    print(f"pages {len(secs)}  s/page median {st.median(secs):.2f}  mean {st.mean(secs):.2f}  "
          f"tables {sum(n for _, n in res)}")


if __name__ == "__main__":
    main()
