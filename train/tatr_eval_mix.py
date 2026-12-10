"""Text layer: our grid (with and without the stacked-value split), TATR's grid, and the mixed
grids for a range of thresholds, on a run's final tables.
usage: eval_mix.py RUN_DIR REF_DIR OUT.pkl"""
import sys, os, pickle, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT = Path(r"C:/coding/pdf_table_extractor")
sys.path[:0] = [str(ROOT / "bench"), str(ROOT), str(ROOT / "out/tatr")]
import numpy as np
from tablefind import tatr, structure_learned as L  # noqa: E402

TAUS = (0.0, 0.3, 0.6, 0.9, 1.01)   # 0: always ours; 1.01: always TATR
COMBOS = sorted({(x, 0.0) for x in TAUS} | {(0.0, x) for x in TAUS} | {(x, x) for x in TAUS})



# ---- grid mixing: our row breaks and column gaps where our models are sure, TATR's elsewhere
# (moved here from tablefind/tatr.py; only this experiment uses it)
def line_rows(objs, P, to_img):
    """The TATR row of each text line of P (by most of its words), or None per line."""
    rows = tatr._nms_1d([o for o in objs if o[0] == "row"], 1, 3)
    if not rows:
        return None
    cuts = tatr._bounds(rows, 1, 3)
    out = []
    for ln in P["lines"]:
        votes = [tatr._index(to_img((w.x0 + w.x1) / 2, (w.top + w.bottom) / 2)[1], cuts) for w in ln]
        out.append(max(set(votes), key=votes.count))
    return out


def column_cuts(objs, to_img, x_from_img):
    """Page x of the cuts between TATR's columns."""
    cols = tatr._nms_1d([o for o in objs if o[0] == "column"], 0, 2)
    return [x_from_img(c) for c in tatr._bounds(cols, 0, 2)]


def mix(P, probs, objs, to_img, tau_rows: float = 0.5, tau_cols: float = 0.5):
    """Not used by tablefind (results/grid_mix_2026-11-29.md: always taking
    TATR's boundaries beat every threshold, and picking a whole grid beat both).
    Our layout and TATR's, decision by decision: each row break (between two
    neighbouring lines) and each candidate column gap is taken from our models
    when they are sure (|p - 0.5| * 2 >= tau), otherwise from TATR. Returns
    (column separators, rows as lists of line indexes), or None."""
    lr = line_rows(objs, P, to_img)
    if lr is None:
        return None
    pr = probs.get("rows", [])
    rows = [[0]]
    for k in range(1, len(P["lines"])):
        p = pr[k - 1] if k - 1 < len(pr) else 0.5
        brk = (p >= 0.5) if abs(p - 0.5) * 2 >= tau_rows else (lr[k] != lr[k - 1])
        if brk:
            rows.append([k])
        else:
            rows[-1].append(k)
    cands = probs.get("cands", [])
    pc = probs.get("cols", [])
    # pixels -> page x: invert to_img on two points
    a0, _ = to_img(0.0, 0.0)
    a1, _ = to_img(100.0, 0.0)
    sc = (a1 - a0) / 100.0
    cuts = column_cuts(objs, to_img, lambda px: (px - a0) / sc)
    score = []
    for (a, z), p in zip(cands, pc):
        if abs(p - 0.5) * 2 >= tau_cols:
            score.append(p)
        else:
            score.append(0.9 if any(a - 1.0 <= c <= z + 1.0 for c in cuts) else 0.1)
    seps = L.pick_gutters([(a, z, None) for a, z in cands], score, 0.5) if cands else []
    return seps, rows

def job(args):
    pdf, page, boxes = args
    os.environ.setdefault("TABLEFIND_WORDS", "pdf")
    from methods import Docs, load_views
    from tablefind import tatr, structure_learned as L, structure_net as N
    from tablefind.structure import to_html, finish
    docs = Docs(pdf)
    out = []
    try:
        views = load_views(docs, page - 1)
        v = views[0]
        for b in boxes:
            rec = {}
            if len(views) == 1 and v.turn == 0:
                try:
                    P = L.prep(v, b)
                    if P is not None:
                        pr = {}
                        seps, rows = N.layout_blend(P, probs=pr)
                        rec["probs"], rec["nlines"] = pr, len(P["lines"])
                        rec["ours0"] = to_html(finish(v, b, P, seps, rows, stack_split=False))
                        rec["ours1"] = to_html(finish(v, b, P, seps, rows, stack_split=True))
                        t = time.perf_counter()
                        objs, to_img = tatr.objects(docs.pdfium, page - 1, v, b)
                        rec["ms"] = (time.perf_counter() - t) * 1000
                        if objs is not None:
                            g = tatr.read(docs.pdfium, page - 1, v, b, P, found=(objs, to_img))
                            rec["tatr"] = to_html(g) if g else None
                            rec["mix"] = {}
                            for tr, tc in COMBOS:
                                m = mix(P, pr, objs, to_img, tr, tc)
                                if m is not None:
                                    for ss in (0, 1):
                                        rec["mix"][tr, tc, ss] = to_html(finish(v, b, P, m[0], m[1], stack_split=bool(ss)))
                except Exception:  # noqa: BLE001
                    import traceback
                    rec["err"] = traceback.format_exc()[-500:]
            out.append(rec)
    finally:
        docs.close()
    return out


def pair(j):
    from run_structure import _pair_scores
    return _pair_scores(j)


def main(run, ref, outp):
    from run_bench import add_lgbm, page_key
    from run_structure import _select_ours
    from tablefind.geometry import iou
    from scipy.optimize import linear_sum_assignment
    dev = set(json.load(open(ROOT / "data/dev_groups.json")))
    res = [dict(r, pred=dict(r["pred"])) for r in sorted(pickle.load(open(Path(run) / "raw.pkl", "rb"))["results"], key=page_key)]
    train = [r for r in sorted(pickle.load(open(Path(ref) / "raw.pkl", "rb"))["results"], key=page_key) if r["group"] not in dev]
    add_lgbm(res, "align_nn", train=train)
    T, jobs = [], []
    for r in res:
        idx = _select_ours(r, "align_nn", r["pred"].get("align_nn_lgbm"))
        preds = [(r["pred"]["align_nn"][k][0], r["html"]["align_nn"][k]) for k in idx]
        match = {}
        if preds and r["gt"]:
            C = np.array([[iou(g, b) for g in r["gt"]] for b, _ in preds])
            I, J = linear_sum_assignment(C, maximize=True)
            match = {i: (j, C[i, j]) for i, j in zip(I, J) if C[i, j] >= .5}
        T.append(dict(r=r, preds=preds, match=match))
        if preds:
            jobs.append((r["pdf"], r["page"], [b for b, _ in preds]))
    t = time.time()
    with ProcessPoolExecutor(int(os.environ.get("W", "12"))) as ex:
        got = list(ex.map(job, jobs, chunksize=1))
    print(f"{sum(len(j[2]) for j in jobs)} tables in {time.time() - t:.0f} s", flush=True)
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
            t_ = dict(dataset=r["dataset"], group=r["group"], dev=r["group"] in dev, pdf=Path(r["pdf"]).name,
                      page=r["page"], i=i, run_html=h, gt=gh, **rec)
            tables.append(t_)
            if gh is None:
                continue
            k = len(tables) - 1
            for name in ("run_html", "ours0", "ours1", "tatr"):
                if t_.get(name):
                    pj.append((k, name, t_[name], gh))
            for key, h2 in (t_.get("mix") or {}).items():
                pj.append((k, ("mix",) + key, h2, gh))
    print("pairs", len(pj), flush=True)
    with ProcessPoolExecutor(14) as ex:
        for (k, name, _, _), s in zip(pj, ex.map(pair, [(p, g) for _, _, p, g in pj], chunksize=16)):
            tables[k].setdefault("s", {})[name] = s
    for t_ in tables:
        t_.pop("mix", None)   # keep the file small: scores only
    pages = [dict(dataset=e["r"]["dataset"], dev=e["r"]["group"] in dev,
                  ngt=len([h for h in e["r"]["gt_html"] if h is not None]), npred=len(e["preds"])) for e in T]
    pickle.dump(dict(tables=tables, pages=pages), open(outp, "wb"))
    errs = [t_["err"] for t_ in tables if t_.get("err")]
    print("saved", outp, "errors", len(errs), errs[:1])


if __name__ == "__main__":
    main(*sys.argv[1:4])
