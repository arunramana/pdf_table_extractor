"""Benchmark the rows-and-columns step the way the paper does.

    python bench/run_structure.py extract data/manifest_struct.jsonl --out results/struct --workers 14
    python bench/run_structure.py score results/struct --dev-groups data/dev_groups.json

The rows-and-columns method is set with TABLEFIND_STRUCT (blend, net,
learned or rules; default blend). `score --dev-only` scores the dev pages
alone, for choosing settings without looking at the benchmark pages.

Every method returns, for each table it finds, a box and the table as HTML.
Scoring follows soricm/table-extraction-benchmark exactly (code in
bench/paper_metrics, unchanged):
  * per page, predictions and answer-key tables are paired by IoU with the
    Hungarian method;
  * for each pair: GriTS-Topology, GriTS-Content and TEDS on normalised HTML;
  * a pair counts as found if IoU >= 0.5, weighted by its structure score;
    unpaired predictions count 0; P = found / #predictions,
    R = found / #answer-key tables, F1 = 2PR / (P + R).
"Raw" is the plain detection F1 (no weighting).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from tablefind.geometry import iou  # noqa: E402

PAPER = {  # results.csv of the paper: Raw, Topology, Content, TEDS
    ("brgm", "pdfplumber"): (0.74, 0.63, 0.56, 0.54),
    ("brgm", "camelot_lattice"): (0.83, 0.76, 0.68, 0.68),
    ("brgm", "pymupdf"): (0.85, 0.71, 0.64, 0.62),
    ("brgm", "docling"): (0.86, 0.84, 0.80, 0.79),
    ("icdar", "pdfplumber"): (0.63, 0.50, 0.43, 0.41),
    ("icdar", "camelot_lattice"): (0.66, 0.57, 0.51, 0.50),
    ("icdar", "pymupdf"): (0.76, 0.59, 0.51, 0.49),
    ("icdar", "docling"): (0.99, 0.97, 0.90, 0.90),
}
BASELINES = ("pdfplumber", "pymupdf", "camelot_lattice", "docling", "ocria")  # docling, ocria: bench/run_{docling,ocria}_structure.py


# ------------------------------------------------------------ the paper's adapters
def list_to_html_table(data):
    """Verbatim from the paper's table_extractor.py (None -> "None", no escaping)."""
    html = ["<table>"]
    for row in data:
        html.append("<tr>")
        for cell in row:
            html.append(f"<td>{cell}</td>")
        html.append("</tr>")
    html.append("</table>")
    return "".join(html)


def s_pdfplumber(docs, i):
    from methods import _shift
    page = docs.plumber.pages[i]
    out = [(tuple(t.bbox), 1.0, list_to_html_table(t.extract())) for t in page.find_tables()]
    return _shift(docs, i, out)


def s_pymupdf(docs, i):
    page = docs.mupdf[i]
    return [(tuple(t.bbox), 1.0, list_to_html_table(t.extract())) for t in page.find_tables().tables]


def s_camelot_lattice(docs, i):
    import camelot
    from tablefind.loader import visible_box
    cb = visible_box(docs.pdfium[i])
    out = []
    for t in camelot.read_pdf(docs.path, pages=str(i + 1), flavor="lattice", suppress_stdout=True):
        if all(str(v).strip() == "" for v in t.df.values.flatten()):
            continue  # the paper skips tables with no text at all
        x1, y1, x2, y2 = t._bbox
        out.append(((x1 - cb[0], cb[3] - y2, x2 - cb[0], cb[3] - y1), 1.0,
                    t.df.to_html(index=False, header=False).replace("\n", "")))
    return out


# ------------------------------------------------------------------ extract
def _run_doc(pdf, pages, methods):
    from methods import Docs, load_views, m_align_nn, m_nn
    from tablefind.orient import view_box_to_page
    from tablefind.structure import read_table, to_html
    docs = Docs(pdf)
    if os.environ.get("TABLEFIND_DEGRADE") or os.environ.get("TABLEFIND_OCR_CACHE"):  # bench/degrade.py
        import degrade
        degrade.install()
        docs.pdfium._tf_name = Path(pdf).name
    if "pdfplumber" in methods:
        docs.plumber.pages
    docs.pdfium
    from tablefind import structure_learned
    structure_learned.models()  # one-off load per worker, not timed
    from tablefind import structure_net
    structure_net.session()  # one-off load per worker, not timed
    if "pymupdf" in methods:
        docs.mupdf
    fn = {"pdfplumber": s_pdfplumber, "pymupdf": s_pymupdf, "camelot_lattice": s_camelot_lattice}
    out = []
    try:
        for p in pages:
            rec = {"pdf": pdf, "page": p, "pred": {}, "html": {}, "ms": {}, "err": {}}
            for m in methods:
                t = time.perf_counter()
                try:
                    if m in fn:
                        res = fn[m](docs, p - 1)
                        rec["pred"][m] = [(b, s) for b, s, _ in res]
                        rec["html"][m] = [h for _, _, h in res]
                    else:  # ours: candidates first, then rows and columns for each
                        cands = (m_align_nn if m == "align_nn" else m_nn)(docs, p - 1, rec)
                        rec["pred"][m] = cands
                        t1 = time.perf_counter()
                        views = load_views(docs, p - 1)
                        # each candidate's view and box in it (the net alone reads the main view)
                        where = (docs._page_cache["where"] if m == "align_nn"
                                 else [(0, b) for b, _ in cands])
                        t2 = time.perf_counter()
                        smethod = os.environ.get("TABLEFIND_STRUCT", "blend")
                        srcs = [views[vi] for vi, _ in where]
                        if os.environ.get("TABLEFIND_WORDS") == "image":
                            # rebuild every table from its rendered area, as words="image" does
                            from tablefind.ocr import table_pages
                            for vi in sorted({vi for vi, _ in where}):
                                idx = [k for k, w in enumerate(where) if w[0] == vi]
                                for k, src in zip(idx, table_pages(docs.pdfium, p - 1, views[vi],
                                                                   [where[k][1] for k in idx])):
                                    srcs[k] = src
                        read = [read_table(src, b, smethod) for src, (_, b) in zip(srcs, where)]
                        # boxes trimmed of captions / footnotes the table step dropped
                        rec["pred"][m] = [(tuple(view_box_to_page(src, nb)), s)
                                          for src, (nb, _), (_, s) in zip(srcs, read, cands)]
                        rec["html"][m] = [to_html(g) for _, g in read]
                        n = max(1, len(cands))
                        rec[f"{m}_struct_ms_per_table"] = (time.perf_counter() - t2) * 1000 / n
                        t += t2 - t1  # do not charge the second page read
                except Exception as e:  # noqa: BLE001 - a crash counts as "found nothing"
                    rec["pred"][m], rec["html"][m] = [], []
                    rec["err"][m] = f"{type(e).__name__}: {e}"[:200]
                rec["ms"][m] = (time.perf_counter() - t) * 1000
                if docs._plumber is not None:
                    docs._plumber.pages[p - 1].close()
            out.append(rec)
    finally:
        docs.close()
    return out


def extract(args):
    from run_bench import page_key
    with open(args.manifest, encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    if args.datasets:
        rows = [r for r in rows if r["dataset"] in args.datasets]
    if args.limit:
        rows = rows[: args.limit]
    base = Path(args.manifest).resolve().parent
    by_pdf = defaultdict(list)
    for r in rows:
        r["_pdf"] = str((base / r["pdf"]).resolve())
        by_pdf[r["_pdf"]].append(r["page"])
    results = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_doc, pdf, sorted(pages), args.methods) for pdf, pages in by_pdf.items()]
        for k, f in enumerate(as_completed(futs), 1):
            results.extend(f.result())
            if k % 100 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)} documents", flush=True)
    gt = {(r["_pdf"], r["page"]): r for r in rows}
    for rec in results:
        g = gt[(rec["pdf"], rec["page"])]
        rec["dataset"], rec["group"] = g["dataset"], g.get("group", rec["pdf"])
        rec["gt"] = [tuple(b) for b in g["tables"]]
        rec["gt_html"] = g["html"]
    results.sort(key=page_key)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / "raw.pkl", "wb") as fh:
        pickle.dump({"results": results, "wall_s": time.perf_counter() - t0,
                     "workers": args.workers, "methods": args.methods}, fh)
    print(f"extracted {len(results)} pages in {time.perf_counter() - t0:.0f}s")


# -------------------------------------------------------------------- score
def _pair_scores(job):
    """(pred_html, gt_html) -> (grits_top, grits_con, teds), the paper's _norm scores."""
    from paper_metrics.grits import grits_from_html
    from paper_metrics.teds import evaluate_TE_TEDS
    from paper_metrics.utils import normalize_cell
    ph, gh = job
    if gh is None:
        return None
    try:
        g = grits_from_html(normalize_cell(gh), normalize_cell(ph))
        t = evaluate_TE_TEDS(ph, gh)["teds_norm"]
        return g["grits_top"], g["grits_con"], t
    except Exception:  # noqa: BLE001 - the paper scores a failure as 0
        return 0.0, 0.0, 0.0


def _select_ours(r, m, scored):
    """Our final tables: rescored candidates, NMS, score >= 0.5. Returns indexes."""
    from tablefind.pipeline import select
    return select(scored if scored is not None else r["pred"][m])


def score(args):
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    from run_bench import add_lgbm, page_key

    with open(Path(args.results) / "raw.pkl", "rb") as fh:
        data = pickle.load(fh)
    all_results = sorted(data["results"], key=page_key)
    dev = set()
    if args.dev_groups:
        with open(args.dev_groups, encoding="utf-8") as fh:
            dev = set(json.load(fh))
    views = {"all_pages": all_results,
             "no_dev": [r for r in all_results if r["group"] not in dev]}
    if args.dev_only:  # for choosing settings: score the dev pages alone
        views = {"all_pages": [r for r in all_results if r["group"] in dev],
                 "no_dev": [r for r in all_results if r["group"] in dev]}
    methods = list(data["methods"])
    train_ref = None
    if args.rescorer_from:   # fold models learnt on another run (e.g. words=pdf)
        train_ref = []   # several runs (comma-separated) are pooled
        for src in args.rescorer_from.split(","):
            with open(Path(src) / "raw.pkl", "rb") as fh:
                train_ref += [r for r in sorted(pickle.load(fh)["results"], key=page_key)
                              if r["group"] not in dev]
    report = {}
    for vname, results in views.items():
        results = [dict(r, pred=dict(r["pred"])) for r in results]
        if "align_nn" in methods and vname == "no_dev":
            add_lgbm(results, "align_nn", train=train_ref)  # out-of-fold, grouped by document/company
        final = {}  # (page index, method) -> list of (box, html)
        for ri, r in enumerate(results):
            for m in methods:
                if m not in r["pred"]:
                    continue
                if m in BASELINES:
                    final[ri, m] = [(b, h) for (b, _), h in zip(r["pred"][m], r["html"][m])]
                elif m == "align_nn" and vname == "no_dev":
                    idx = _select_ours(r, m, r["pred"].get("align_nn_lgbm"))
                    final[ri, "hybrid"] = [(r["pred"][m][k][0], r["html"][m][k]) for k in idx]
                elif m == "nn":
                    idx = _select_ours(r, m, None)
                    final[ri, "nn"] = [(r["pred"][m][k][0], r["html"][m][k]) for k in idx]
        # Hungarian pairing per page, then structure scores for pairs at IoU >= 0.5
        rows = defaultdict(list)   # (dataset, method) -> [iou, top, con, teds]
        ngt = defaultdict(int)
        jobs, where = [], []
        for (ri, m), preds in final.items():
            r = results[ri]
            ngt[r["dataset"], m] += len(r["gt"])
            if not preds:
                continue
            if not r["gt"]:
                rows[r["dataset"], m] += [[0.0, 0, 0, 0] for _ in preds]
                continue
            C = np.array([[iou(g, b) for g in r["gt"]] for b, _ in preds])
            I, J = linear_sum_assignment(C, maximize=True)
            paired = set(I.tolist())
            for i, j in zip(I, J):
                rows[r["dataset"], m].append([C[i, j], 0.0, 0.0, 0.0])
                if C[i, j] >= 0.5:
                    jobs.append((preds[i][1], r["gt_html"][j]))
                    where.append(((r["dataset"], m), len(rows[r["dataset"], m]) - 1))
            rows[r["dataset"], m] += [[0.0, 0, 0, 0] for k in range(len(preds)) if k not in paired]
        print(f"[{vname}] scoring {len(jobs)} table pairs ...", flush=True)
        with ProcessPoolExecutor(args.workers) as ex:
            for (key, k), sc in zip(where, ex.map(_pair_scores, jobs, chunksize=4)):
                if sc is None:   # no answer-key HTML for that table: count as found, unscored
                    sc = (float("nan"),) * 3
                rows[key][k][1:] = list(sc)
        out = {}
        for key in sorted(rows):
            a = np.array(rows[key], dtype=float)
            ok = ~np.isnan(a[:, 1])
            a = a[ok]
            n_gt = ngt[key] - int((~ok).sum())
            res = {"preds": len(a), "tables": n_gt}
            for col, name in ((None, "raw"), (1, "grits_top"), (2, "grits_con"), (3, "teds")):
                w = (a[:, 0] >= 0.5) * (1.0 if col is None else a[:, col])
                tp = w.sum()
                p, rr = tp / max(1e-10, len(a)), tp / max(1, n_gt)
                res[name] = 2 * p * rr / (p + rr) if p + rr > 0 else 0.0
            out[f"{key[0]}|{key[1]}"] = res
        report[vname] = out
    # timing
    tm = {}
    for m in methods:
        g = [r for r in all_results if m in r["ms"]]
        if g:
            ms = sorted(r["ms"][m] for r in g)
            tm[m] = {"ms_median": ms[len(ms) // 2], "ms_mean": sum(ms) / len(ms)}
            s = [r[f"{m}_struct_ms_per_table"] for r in g if f"{m}_struct_ms_per_table" in r]
            if s:
                tm[m]["struct_ms_per_table_mean"] = sum(s) / len(s)
                tm[m]["struct_ms_per_table_median"] = sorted(s)[len(s) // 2]
    report["timing"] = tm
    Path(args.results, "struct_scores.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = to_markdown(report)
    Path(args.results, "struct_scores.md").write_text(md, encoding="utf-8")
    print(md)


def to_markdown(rep):
    out = []
    out.append("### Check against the paper (all answer-key pages, as the paper used)\n")
    out.append("| Dataset | Method | Raw | GriTS-Top | GriTS-Con | TEDS | Paper (Raw / Top / Con / TEDS) |")
    out.append("|---|---|---|---|---|---|---|")
    for key, r in rep["all_pages"].items():
        ds, m = key.split("|")
        pap = PAPER.get((ds, m))
        ps = " / ".join(f"{v:.2f}" for v in pap) if pap else "-"
        out.append(f"| {ds} | {m} | {r['raw']:.3f} | {r['grits_top']:.3f} | {r['grits_con']:.3f} "
                   f"| {r['teds']:.3f} | {ps} |")
    out.append("\n### Benchmark (dev pages left out)\n")
    out.append("| Dataset | Method | Tables | Raw | GriTS-Top | GriTS-Con | TEDS |")
    out.append("|---|---|---|---|---|---|---|")
    for key, r in rep["no_dev"].items():
        ds, m = key.split("|")
        out.append(f"| {ds} | {m} | {r['tables']} | {r['raw']:.3f} | {r['grits_top']:.3f} "
                   f"| {r['grits_con']:.3f} | {r['teds']:.3f} |")
    out.append("\n### Time per page (1 core per worker)\n")
    for m, t in rep["timing"].items():
        extra = (f", rows and columns {t['struct_ms_per_table_median']:.1f} ms per candidate (median; "
                 f"mean {t['struct_ms_per_table_mean']:.1f})"
                 if "struct_ms_per_table_mean" in t else "")
        out.append(f"* {m}: median {t['ms_median']:.0f} ms, mean {t['ms_mean']:.0f} ms{extra}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("manifest")
    e.add_argument("--out", default="results/struct")
    e.add_argument("--methods", nargs="+",
                   default=["pdfplumber", "pymupdf", "camelot_lattice", "align_nn", "nn"])
    e.add_argument("--datasets", nargs="*")
    e.add_argument("--workers", type=int, default=os.cpu_count())
    e.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("results")
    s.add_argument("--dev-groups", default=None)
    s.add_argument("--dev-only", action="store_true", help="score only the dev pages (to choose settings)")
    s.add_argument("--workers", type=int, default=os.cpu_count())
    s.add_argument("--rescorer-from", default=None,
                   help="learn the out-of-fold rescorer on another run's candidates (to compare word sources)")
    a = ap.parse_args()
    extract(a) if a.cmd == "extract" else score(a)


if __name__ == "__main__":
    main()
