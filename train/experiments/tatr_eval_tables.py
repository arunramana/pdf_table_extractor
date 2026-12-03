"""Offline check of the Table Transformer fallback on a run's final tables.

usage: eval_tatr.py RUN_DIR REF_DIR OUT.pkl [datasets...]
For every final table (out-of-fold rescorer as in run_structure score, dev pages kept
and flagged), store: our html, TATR html, our row/column probabilities, ours and TATR
scores against the answer key."""
import sys, os, pickle, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT = Path(__file__).resolve().parents[2]   # the repository
sys.path[:0] = [str(ROOT / "bench"), str(ROOT)]
import numpy as np
from scipy.optimize import linear_sum_assignment


def job(args):
    pdf, page, boxes = args
    os.environ.setdefault("TABLEFIND_WORDS", "pdf")
    from methods import Docs, load_views
    from tablefind import tatr, structure_learned as L, structure_net as N
    from tablefind.structure import to_html
    docs = Docs(pdf)
    out = []
    try:
        views = load_views(docs, page - 1)
        v = views[0]
        for b in boxes:
            rec = {"probs": None, "tatr": None, "ms": 0.0}
            if len(views) == 1 and v.turn == 0:
                try:
                    P = L.prep(v, b)
                    if P is not None:
                        pr = {}
                        N.layout_blend(P, probs=pr)
                        rec["probs"] = pr
                        rec["nlines"] = len(P["lines"])
                    t = time.perf_counter()
                    g = tatr.read(docs.pdfium, page - 1, v, b, P)
                    rec["ms"] = (time.perf_counter() - t) * 1000
                    rec["tatr"] = to_html(g) if g else None
                except Exception as e:  # noqa: BLE001
                    rec["err"] = repr(e)[:200]
            out.append(rec)
    finally:
        docs.close()
    return out


def pair(j):
    from run_structure import _pair_scores
    return _pair_scores(j)


def main(run, ref, outp, dss):
    from run_bench import add_lgbm, page_key
    from run_structure import _select_ours
    from tablefind.geometry import iou
    dev = set(json.load(open(ROOT / "data/dev_groups.json")))
    res = [dict(r, pred=dict(r["pred"])) for r in sorted(pickle.load(open(Path(run) / "raw.pkl", "rb"))["results"], key=page_key)]
    if dss:
        res = [r for r in res if r["dataset"] in dss]
    train = [r for r in sorted(pickle.load(open(Path(ref) / "raw.pkl", "rb"))["results"], key=page_key) if r["group"] not in dev]
    # out-of-fold for benchmark pages; dev pages scored by a model trained on all benchmark pages
    add_lgbm(res, "align_nn", train=train)
    T, jobs = [], []
    for r in res:
        idx = _select_ours(r, "align_nn", r["pred"].get("align_nn_lgbm"))
        preds = [(r["pred"]["align_nn"][k][0], r["html"]["align_nn"][k]) for k in idx]
        if not preds:
            T.append(dict(r=r, preds=[], match={})); continue
        match = {}
        if r["gt"]:
            C = np.array([[iou(g, b) for g in r["gt"]] for b, _ in preds])
            I, J = linear_sum_assignment(C, maximize=True)
            match = {i: (j, C[i, j]) for i, j in zip(I, J) if C[i, j] >= .5}
        T.append(dict(r=r, preds=preds, match=match))
        jobs.append((r["pdf"], r["page"], [b for b, _ in preds]))
    t = time.time()
    with ProcessPoolExecutor(int(os.environ.get("W", "12"))) as ex:
        got = list(ex.map(job, jobs, chunksize=1))
    print(f"tatr on {sum(len(j[2]) for j in jobs)} tables in {time.time() - t:.0f} s", flush=True)
    it = iter(got)
    tables, pj = [], []
    for e in T:
        if not e["preds"]:
            continue
        recs = next(it)
        r = e["r"]
        for i, ((b, h), rec) in enumerate(zip(e["preds"], recs)):
            j = e["match"].get(i)
            gh = r["gt_html"][j[0]] if j else None
            tables.append(dict(dataset=r["dataset"], group=r["group"], dev=r["group"] in dev, pdf=Path(r["pdf"]).name,
                               page=r["page"], i=i, gt_j=j[0] if j else None, iou=j[1] if j else 0.0,
                               ours=h, gt=gh, **rec))
            if gh is not None:
                pj.append((len(tables) - 1, "s_ours", h, gh))
                if rec["tatr"]:
                    pj.append((len(tables) - 1, "s_tatr", rec["tatr"], gh))
    with ProcessPoolExecutor(14) as ex:
        for (k, name, _, _), s in zip(pj, ex.map(pair, [(p, g) for _, _, p, g in pj], chunksize=4)):
            tables[k][name] = s
    # per page bookkeeping for F1: number of GT tables and of final preds
    pages = [dict(dataset=e["r"]["dataset"], dev=e["r"]["group"] in dev, ngt=len([h for h in e["r"]["gt_html"] if h is not None]),
                  npred=len(e["preds"])) for e in T]
    pickle.dump(dict(tables=tables, pages=pages), open(outp, "wb"))
    print("saved", outp)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
