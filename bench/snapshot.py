"""Regression check: record every intermediate output of our pipeline on a
fixed set of pages, then compare two recordings exactly.

    python bench/snapshot.py record data/manifest_struct.jsonl results/snap_before.pkl --pages 200
    python bench/snapshot.py compare results/snap_before.pkl results/snap_after.pkl

Recorded per page: what ships, i.e. every view `read_views` makes (words,
rules, turn) and every table `TableFinder.find` returns (box, score, source,
rotation, cells); and the stages behind it on the plain text-layer page: the
words and rules the reader found, the alignment candidates (box, score,
features), the net's probability map and boxes, the hybrid candidates, and
the rows-and-columns HTML of every hybrid candidate. Also the time each stage
took (single process, so timings are comparable).

--words picks how the shipped path reads the page (default pdf; auto, image
and scan need the OCR extra), --fallback turns on the Table Transformer step.
Record and compare with the same options.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import json
import pickle
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))


def _pages(manifest: str, n: int, seed: int = 0):
    with open(manifest, encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    random.Random(seed).shuffle(rows)
    base = Path(manifest).resolve().parent
    return [(str((base / r["pdf"]).resolve()), r["page"]) for r in rows[:n]]


def record(args):
    import pypdfium2 as pdfium
    from methods import Docs, m_align, m_align_nn, m_nn
    from tablefind import TableFinder
    from tablefind.loader import load_pdfium
    from tablefind.nn import rasterize
    from tablefind.ocr import read_views
    from tablefind.structure import table_html

    pages = _pages(args.manifest, args.pages)
    out, tm = [], {"load": 0.0, "align": 0.0, "nn": 0.0, "align_nn": 0.0, "struct": 0.0,
                   "views": 0.0, "api": 0.0}
    finder = TableFinder(words=args.words, fallback={"unsure": True, "all": "all"}.get(args.fallback, False))
    # warm up (model load, imports) so it is not billed to the first page
    d = Docs(pages[0][0]); m_nn(d, pages[0][1] - 1, {}); finder.find(d.pdfium, [pages[0][1]]); d.close()
    for pdf, p in pages:
        docs = Docs(pdf)
        try:
            rec = {"pdf": Path(pdf).name, "page": p}
            t = time.perf_counter()
            pd = load_pdfium(docs.pdfium, p - 1)
            tm["load"] += time.perf_counter() - t
            rec["page_data"] = (pd.width, pd.height, pd.rotation, pd.n_chars, pd.n_images,
                                [(w.x0, w.top, w.x1, w.bottom, w.text) for w in pd.words],
                                list(pd.hsegs), list(pd.vsegs))
            rec["raster"] = hashlib.sha1(rasterize(pd).tobytes()).hexdigest()
            for name, fn in (("align", m_align), ("nn", m_nn), ("align_nn", m_align_nn)):
                extra = {}
                t = time.perf_counter()
                rec[name] = fn(docs, p - 1, extra)
                tm[name] += time.perf_counter() - t
                if f"{name}_cands" in extra:
                    rec[name + "_cands"] = extra[f"{name}_cands"]
            t = time.perf_counter()
            rec["html"] = [table_html(pd, b) for b, _ in rec["align_nn"]]
            tm["struct"] += time.perf_counter() - t
            t = time.perf_counter()
            views = read_views(docs.pdfium, p - 1, args.words)
            tm["views"] += time.perf_counter() - t
            rec["views"] = [(v.width, v.height, v.rotation, v.turn,
                             [(w.x0, w.top, w.x1, w.bottom, w.text) for w in v.words],
                             list(v.hsegs), list(v.vsegs)) for v in views]
            t = time.perf_counter()
            rec["tables"] = [(x.box, x.score, x.source, x.rotation, x.cells)
                             for x in finder.find(docs.pdfium, [p])]
            tm["api"] += time.perf_counter() - t
        finally:
            docs.close()
        out.append(rec)
    n = len(pages)
    timing = {k: v * 1000 / n for k, v in tm.items()}
    with open(args.out, "wb") as fh:
        pickle.dump({"records": out, "ms_per_page": timing, "python": sys.version}, fh)
    print(f"recorded {n} pages -> {args.out}")
    print("ms per page: " + ", ".join(f"{k} {v:.1f}" for k, v in timing.items()))


def _diff(a, b, path="", out=None, limit=20, tol=0.0):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
            return out
        for i, (x, y) in enumerate(zip(a, b)):
            _diff(x, y, f"{path}[{i}]", out, limit, tol)
    elif isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}.{k}: only in {'after' if k not in a else 'before'}")
            else:
                _diff(a[k], b[k], f"{path}.{k}", out, limit, tol)
    elif tol and isinstance(a, float) and isinstance(b, float):
        if not math.isclose(a, b, rel_tol=tol, abs_tol=tol):
            out.append(f"{path}: {a!r} != {b!r} (beyond tol {tol})")
    elif a != b:
        out.append(f"{path}: {a!r:.80} != {b!r:.80}")
    return out


def compare(args):
    with open(args.before, "rb") as fa, open(args.after, "rb") as fb:
        A, B = pickle.load(fa), pickle.load(fb)
    diffs = _diff(A["records"], B["records"], "records", tol=args.tol)
    ta, tb = A["ms_per_page"], B["ms_per_page"]
    print("stage      before ms  after ms  change")
    for k in ta:
        print(f"{k:<10} {ta[k]:9.1f} {tb.get(k, float('nan')):9.1f}  {100 * (tb.get(k, 0) / ta[k] - 1):+5.1f}%")
    if diffs:
        print(f"\nOUTPUTS DIFFER ({len(diffs)}+ differences), first ones:")
        print("\n".join(diffs))
        sys.exit(1)
    same = "Identical" if not args.tol else f"Equal within {args.tol:g}:"
    print(f"\n{same} outputs on all {len(A['records'])} pages.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("manifest")
    r.add_argument("out")
    r.add_argument("--pages", type=int, default=200)
    r.add_argument("--words", default="pdf", choices=("pdf", "auto", "image", "scan"),
                   help="how the shipped path reads each page (default pdf)")
    r.add_argument("--fallback", choices=("unsure", "all"), help="also run the Table Transformer step")
    c = sub.add_parser("compare")
    c.add_argument("before")
    c.add_argument("after")
    c.add_argument("--tol", type=float, default=0.0,
                   help="compare floats within this relative/absolute tolerance (default: exact)")
    a = ap.parse_args()
    record(a) if a.cmd == "record" else compare(a)


if __name__ == "__main__":
    main()
