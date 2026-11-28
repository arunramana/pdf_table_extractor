"""Time the shipped API on the same pages as bench/run_docling_structure.py.

    python bench/run_timing.py data/manifest_struct.jsonl --limit 100 --exclude-groups data/dev_groups.json

One process, one thread (set OMP_NUM_THREADS=1 to be sure). The models load
once, one untimed page runs first, then each page is a separate
`TableFinder.find(pdf, [page])` call, which opens the PDF again, as Docling's
`convert(pdf, page_range=...)` does. Prints milliseconds per page.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from run_docling_structure import pages  # noqa: E402  same seed, same pages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--exclude-groups", default=None)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--words", default="auto")
    a = ap.parse_args()
    from tablefind import TableFinder
    base = Path(a.manifest).resolve().parent
    rows = pages(a.manifest, a.exclude_groups, a.limit)
    tf = TableFinder(words=a.words)
    tf.find(str(base / rows[0]["pdf"]), [rows[0]["page"]])   # warm-up
    ms = []
    for r in rows:
        t = time.perf_counter()
        tf.find(str(base / r["pdf"]), [r["page"]])
        ms.append((time.perf_counter() - t) * 1000)
    s = sorted(ms)
    print(f"tablefind: {len(s)} pages, median {s[len(s) // 2]:.0f} ms, mean {sum(s) / len(s):.0f} ms")


if __name__ == "__main__":
    main()
