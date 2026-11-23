"""Benchmark table *detection* (finding table boxes) on a manifest of pages.

Manifest: JSON Lines, one page per line:
    {"dataset": "fintabnet", "pdf": "data/x.pdf", "page": 1,
     "tables": [[x0, top, x1, bottom], ...]}
Pages are 1-based; boxes are points from the top-left of the MediaBox.
Pages with no tables should be included too (they measure false alarms).

Usage:
    python bench/run_bench.py extract manifest.jsonl --out results/ \
        --methods align align_nn nn pdfplumber pymupdf --workers 8
    python bench/run_bench.py score results/
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from tablefind.geometry import iou  # noqa: E402
from tablefind.pipeline import nms  # noqa: E402

# Score cut-off our methods use to say "this is a table" (baselines: none).
DEFAULT_OURS = 0.5      # align*, nn, and their _lgbm versions
RESCORED = ("align", "align_plumber", "align_nn")
OURS = ("align", "nn")


def page_key(r):
    """Stable order for results. Workers finish in any order, and the LightGBM
    rescorer's bagging depends on row order, so scores must not."""
    return (r["dataset"], Path(r["pdf"]).name, r["page"])


# ----------------------------------------------------------------- extract
def _run_doc(pdf: str, pages: list[int], methods: list[str], slow: set[int]):
    from methods import Docs, METHODS, WITH_EXTRA
    docs = Docs(pdf)
    out = []
    # Open each library's handle up front (not timed): opening a file is a
    # one-off per document, and we want per-page costs.
    if any(m in methods for m in ("align_plumber", "pdfplumber")):
        docs.plumber.pages
    docs.pdfium
    if "pymupdf" in methods:
        docs.mupdf
    try:
        for p in pages:
            rec = {"pdf": pdf, "page": p, "pred": {}, "ms": {}, "err": {}}
            for m in methods:
                if m.startswith("camelot") and p not in slow:
                    continue
                t = time.perf_counter()
                try:
                    if m in WITH_EXTRA:
                        rec["pred"][m] = METHODS[m](docs, p - 1, rec)
                    else:
                        rec["pred"][m] = METHODS[m](docs, p - 1)
                except Exception as e:  # a crash counts as "found nothing"
                    rec["pred"][m] = []
                    rec["err"][m] = f"{type(e).__name__}: {e}"[:200]
                rec["ms"][m] = (time.perf_counter() - t) * 1000
                # pdfplumber caches a parsed page; drop it so the next method
                # pays its own parsing cost.
                if docs._plumber is not None:
                    docs._plumber.pages[p - 1].close()
            out.append(rec)
    finally:
        docs.close()
    return out


def extract(args):
    with open(args.manifest, encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    if args.exclude_groups:
        with open(args.exclude_groups, encoding="utf-8") as fh:
            dev = set(json.load(fh))
        n0 = len(rows)
        rows = [r for r in rows if r.get("group") not in dev]
        print(f"left out {n0 - len(rows)} dev pages")
    if args.limit:
        random.Random(0).shuffle(rows)
        rows = rows[: args.limit]
    base = Path(args.manifest).resolve().parent
    by_pdf: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        pdf = str((base / r["pdf"]).resolve()) if not os.path.isabs(r["pdf"]) else r["pdf"]
        r["_pdf"] = pdf
        by_pdf[pdf].append(r["page"])
    # Slow baselines (Camelot) only on a fixed random subset of pages.
    rnd = random.Random(1)
    slow_keys = {(r["_pdf"], r["page"]) for r in rnd.sample(rows, min(args.slow_pages, len(rows)))}

    results = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_doc, pdf, sorted(pages), args.methods,
                          {p for (q, p) in slow_keys if q == pdf})
                for pdf, pages in by_pdf.items()]
        for k, f in enumerate(as_completed(futs), 1):
            results.extend(f.result())
            if k % 50 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)} documents", flush=True)
    wall = time.perf_counter() - t0

    gt = {(r["_pdf"], r["page"]): r for r in rows}
    for rec in results:
        g = gt[(rec["pdf"], rec["page"])]
        rec["dataset"] = g["dataset"]
        rec["group"] = g.get("group", rec["pdf"])
        rec["gt"] = [tuple(b) for b in g["tables"]]
    results.sort(key=page_key)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "raw.pkl", "wb") as fh:
        pickle.dump({"results": results, "wall_s": wall, "workers": args.workers,
                     "methods": args.methods}, fh)
    print(f"extracted {len(results)} pages in {wall:.1f}s with {args.workers} workers")


# ------------------------------------------------------------------- score
def match(preds, gts, thr):
    """Greedy one-to-one matching by IoU. Returns true positives."""
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(preds)
                    for j, g in enumerate(gts)), reverse=True)
    used_p, used_g, tp = set(), set(), 0
    for v, i, j in pairs:
        if v < thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        tp += 1
    return tp


# LightGBM settings for every rescorer (benchmark folds and the shipped model).
LGBM_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31,
                   min_data_in_leaf=10, feature_fraction=0.9, bagging_fraction=0.8,
                   bagging_freq=1, verbose=-1, seed=0,
                   deterministic=True, num_threads=1)
LGBM_ROUNDS = 300


def add_lgbm(results, base: str, seed=0, folds=5, train=None):
    """Out-of-fold LightGBM scores for every candidate of method `base`,
    stored as method f"{base}_lgbm".

    `train` (default: `results`) are the pages the fold models learn from;
    pass another run's results to score this run's candidates with that
    run's models (same folds), so only the candidates differ, not the model.

    Folds are split by group (a document, or a company for FinTabNet), so a
    group's pages are never in both training and test. Label: the candidate
    overlaps a true table at IoU >= 0.5.
    """
    import lightgbm as lgb
    import numpy as np

    key = f"{base}_cands"
    groups = sorted({r.get("group", r["pdf"]) for r in results})
    random.Random(seed).shuffle(groups)
    fold_of = {d: k % folds for k, d in enumerate(groups)}
    def table(rs):
        X, y, where = [], [], []
        for ri, r in enumerate(rs):
            for ci, (box, _, feats) in enumerate(r.get(key, [])):
                best = max((iou(box, g) for g in r["gt"]), default=0.0)
                X.append(feats)
                y.append(1 if best >= 0.5 else 0)
                where.append((ri, ci))
        f = np.array([fold_of.get(rs[ri].get("group", rs[ri]["pdf"]), -1) for ri, _ in where])
        return np.array(X), np.array(y), where, f

    X, y, where, f = table(results)
    if not len(X):
        return {}
    Xt, yt, _, ft = (X, y, where, f) if train is None else table(train)
    prob = np.zeros(len(y))
    params = dict(LGBM_PARAMS, seed=seed)
    for k in range(folds):
        tr, te = ft != k, f == k
        if te.sum() == 0:
            continue
        if len(set(yt[tr])) < 2:
            prob[te] = float(yt[tr][0])
            continue
        model = lgb.train(params, lgb.Dataset(Xt[tr], yt[tr]), num_boost_round=LGBM_ROUNDS)
        prob[te] = model.predict(X[te])
    name = f"{base}_lgbm"
    for r in results:
        if base in r["pred"]:
            r["pred"][name] = []
            r["ms"][name] = r["ms"][base]
    for (ri, ci), p in zip(where, prob):
        r = results[ri]
        r["pred"][name].append((r[key][ci][0], float(p)))
    # A final model on all data, to ship and to time.
    model = lgb.train(params, lgb.Dataset(X, y), num_boost_round=LGBM_ROUNDS)
    t = time.perf_counter()
    model.predict(X)
    per_cand_ms = (time.perf_counter() - t) * 1000 / len(X)
    for r in results:
        if name in r["ms"]:
            r["ms"][name] += per_cand_ms * len(r.get(key, []))
    return {"model": model, "per_cand_ms": per_cand_ms, "n_cands": len(X),
            "pos_rate": float(y.mean())}


def score(args):
    with open(Path(args.results) / "raw.pkl", "rb") as fh:
        data = pickle.load(fh)
    results = sorted(data["results"], key=page_key)
    if args.exclude_groups:
        with open(args.exclude_groups, encoding="utf-8") as fh:
            dev = set(json.load(fh))
        results = [r for r in results if r.get("group") not in dev]
    lg_info = {}
    for base in RESCORED:
        if any(f"{base}_cands" in r for r in results):
            lg = add_lgbm(results, base)
            if lg:
                lg["model"].save_model(str(Path(args.results) / f"{base}_lgbm.txt"))
                lg_info[base] = {k: v for k, v in lg.items() if k != "model"}

    datasets = sorted({r["dataset"] for r in results})
    methods = []
    for r in results:
        for m in r["pred"]:
            if m not in methods:
                methods.append(m)
    rows = []
    for ds in datasets + ["ALL"]:
        for m in methods:
            pages = [r for r in results if (ds == "ALL" or r["dataset"] == ds) and m in r["pred"]]
            if not pages:
                continue
            row = {"dataset": ds, "method": m, "pages": len(pages),
                   "tables": sum(len(r["gt"]) for r in pages)}
            thr = DEFAULT_OURS if m.split("_")[0] in OURS else 0.0
            for t in (0.5, 0.8):
                tp = npred = 0
                ours = m.split("_")[0] in OURS
                for r in pages:
                    pr_ = nms(r["pred"][m]) if ours else r["pred"][m]
                    preds = [b for b, s in pr_ if s >= thr]
                    npred += len(preds)
                    tp += match(preds, r["gt"], t)
                rec = tp / max(1, row["tables"])
                prec = tp / max(1, npred)
                row[f"R@{t}"] = rec
                row[f"P@{t}"] = prec
                row[f"F1@{t}"] = 2 * rec * prec / max(1e-9, rec + prec)
            if m in RESCORED:
                # Ceiling for any rescorer: keep every candidate.
                tp = sum(match([b for b, _ in r["pred"][m]], r["gt"], 0.5) for r in pages)
                row["cand_R@0.5"] = tp / max(1, row["tables"])
            ms = sorted(r["ms"][m] for r in pages)
            row["ms_median"] = ms[len(ms) // 2]
            row["ms_mean"] = sum(ms) / len(ms)
            row["errors"] = sum(1 for r in pages if m in r.get("err", {}))
            rows.append(row)

    split = {}
    for base in RESCORED + ("nn",):
        g = [r for r in results if f"{base}_load_ms" in r]
        if g:
            split[base] = {"load_ms_mean": sum(r[f"{base}_load_ms"] for r in g) / len(g),
                           "guess_ms_mean": sum(r[f"{base}_guess_ms"] for r in g) / len(g)}
    summary = {"rows": rows, "time_split": split, "lgbm": lg_info,
               "wall_s": data["wall_s"], "workers": data["workers"],
               "pages": len(results)}
    Path(args.results, "scores.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = to_markdown(summary)
    Path(args.results, "scores.md").write_text(md, encoding="utf-8")
    print(md)


def to_markdown(s):
    out = ["| Dataset | Method | Pages | Tables | Recall@0.5 | Precision@0.5 | F1@0.5 "
           "| F1@0.8 | ms/page (median) | Errors |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["rows"]:
        out.append(f"| {r['dataset']} | {r['method']} | {r['pages']} | {r['tables']} "
                   f"| {r['R@0.5']:.3f} | {r['P@0.5']:.3f} | {r['F1@0.5']:.3f} "
                   f"| {r['F1@0.8']:.3f} | {r['ms_median']:.1f} | {r['errors']} |")
    extra = [r for r in s["rows"] if "cand_R@0.5" in r]
    if extra:
        out.append("\nCandidate recall@0.5 (ceiling for the LightGBM rescorer): " +
                   "; ".join(f"{r['method']} {r['dataset']} {r['cand_R@0.5']:.3f}" for r in extra))
    for m, t in s["time_split"].items():
        out.append(f"\n{m} time split: read {t['load_ms_mean']:.1f} ms, "
                   f"guess {t['guess_ms_mean']:.2f} ms per page (mean)")
    out.append(f"\n{s['pages']} pages, {s['wall_s']:.1f}s wall with {s['workers']} workers")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("manifest")
    e.add_argument("--out", default="results")
    e.add_argument("--methods", nargs="+",
                   default=["align", "align_nn", "nn", "pdfplumber", "pymupdf",
                            "camelot_lattice", "camelot_stream"])
    e.add_argument("--workers", type=int, default=os.cpu_count())
    e.add_argument("--limit", type=int, default=0, help="random subset of pages")
    e.add_argument("--exclude-groups", default=None,
                   help="JSON list of groups to leave out (the dev set used while building)")
    e.add_argument("--slow-pages", type=int, default=150,
                   help="pages to run Camelot on (it is slow)")
    s = sub.add_parser("score")
    s.add_argument("results")
    s.add_argument("--exclude-groups", default=None)
    args = ap.parse_args()
    extract(args) if args.cmd == "extract" else score(args)


if __name__ == "__main__":
    main()
