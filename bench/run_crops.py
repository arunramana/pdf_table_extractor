"""Score the shipped API on table crops (one table per page), e.g. the real
scans made by prep_scannedtables.py.

    python bench/run_crops.py data/scannedtables/manifest.jsonl --words scan --out results/crops

Each crop holds one table, so no box pairing is needed: the predicted table
with the best GriTS-Content is scored (0 when nothing is found). Reported
per dataset: found (share of crops with any table), GriTS-Top, GriTS-Con,
seconds per crop. Same GriTS code as run_structure.py (bench/paper_metrics).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))


def _one(job):
    pdf, gt_html, words = job
    from paper_metrics.grits import grits_from_html
    from paper_metrics.utils import normalize_cell
    from tablefind import find_tables
    if os.environ.get("TABLEFIND_DEGRADE") or os.environ.get("TABLEFIND_OCR_CACHE"):  # bench/degrade.py
        import degrade
        degrade.install()
    t = time.perf_counter()
    try:
        tables = find_tables(pdf, words=words)
        err = None
    except Exception as e:  # noqa: BLE001
        tables, err = [], f"{type(e).__name__}: {e}"[:200]
    sec = time.perf_counter() - t
    best = (0.0, 0.0)
    for tb in tables:
        try:
            g = grits_from_html(normalize_cell(gt_html), normalize_cell(tb.html))
            best = max(best, (g["grits_con"], g["grits_top"]))
        except Exception:  # noqa: BLE001
            pass
    return {"pdf": pdf, "n_pred": len(tables), "con": best[0], "top": best[1], "sec": sec, "err": err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--words", default="scan")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    base = Path(a.manifest).resolve().parent
    rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8") if l.strip()]
    jobs = [(str(base / r["pdf"]), r["html"][0], a.words) for r in rows]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_one, jobs, chunksize=1))
    for r, x in zip(rows, res):
        x["dataset"], x["group"] = r["dataset"], r["group"]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with open(Path(a.out) / "crops.jsonl", "w", encoding="utf-8") as fh:
        for x in res:
            fh.write(json.dumps(x) + "\n")
    by = defaultdict(list)
    for x in res:
        by[x["dataset"]].append(x)
    print("| Set | Crops | Found | GriTS-Top | GriTS-Con | s/crop (median) |")
    print("|---|---|---|---|---|---|")
    for d, xs in sorted(by.items()):
        print(f"| {d} | {len(xs)} | {sum(x['n_pred'] > 0 for x in xs) / len(xs):.3f} | "
              f"{st.mean(x['top'] for x in xs):.3f} | {st.mean(x['con'] for x in xs):.3f} | "
              f"{st.median(x['sec'] for x in xs):.1f} |")


if __name__ == "__main__":
    main()
