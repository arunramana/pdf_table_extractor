"""For every Docling table on the extra BRGM pages: our grid and the Table Transformer's on the
same box, both scored against Docling's HTML (GriTS-Top, GriTS-Con), plus what the chooser
needs (row/column probabilities, line count) and our layout (for transformer labels).
usage: agree.py OUT.pkl"""
import sys, os, glob, pickle, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]   # the repository
sys.path[:0] = [str(ROOT / "bench"), str(ROOT)]


def job(args):
    pdf, page, tabs = args
    os.environ["TABLEFIND_WORDS"] = "pdf"
    from methods import Docs, load_views
    from tablefind import tatr, structure_learned as L, structure_net as N
    from tablefind.structure import to_html, finish
    from run_structure import _pair_scores
    docs = Docs(pdf)
    out = []
    try:
        views = load_views(docs, page - 1)
        v = views[0]
        for box, dh in tabs:
            rec = dict(pdf=pdf, page=page, box=box, docling=dh)
            if len(views) != 1 or v.turn != 0:
                out.append(rec); continue
            try:
                P = L.prep(v, box)
                if P is None:
                    out.append(rec); continue
                pr = {}
                seps, rows = N.layout_blend(P, probs=pr)
                g = finish(v, box, P, seps, rows)
                rec.update(probs=pr, nlines=len(P["lines"]), ours=to_html(g), seps=seps,
                           line_boxes=[(min(w.x0 for w in ln), min(w.top for w in ln), max(w.x1 for w in ln),
                                        max(w.bottom for w in ln)) for ln in P["lines"]], rows=rows, box_used=P["box"])
                objs, to_img = tatr.objects(docs.pdfium, page - 1, v, box)
                if objs is not None:
                    gt = tatr.read(docs.pdfium, page - 1, v, box, P, found=(objs, to_img))
                    rec["tatr"] = to_html(gt) if gt else None
                rec["s_ours"] = _pair_scores((rec["ours"], dh))
                if rec.get("tatr"):
                    rec["s_tatr"] = _pair_scores((rec["tatr"], dh))
                    rec["s_pair"] = _pair_scores((rec["tatr"], rec["ours"]))
            except Exception:
                import traceback
                rec["err"] = traceback.format_exc()[-300:]
            out.append(rec)
    finally:
        docs.close()
    return out


if __name__ == "__main__":
    dl = {}
    for f in glob.glob(str(ROOT / "out/brgm_extra/dl/dl_*.pkl")):
        for o in pickle.load(open(f, "rb")):
            if o["tables"]:
                dl[(o["pdf"], o["page"])] = o["tables"]
    jobs = [(pdf, page, tabs) for (pdf, page), tabs in sorted(dl.items())]
    t = time.time()
    with ProcessPoolExecutor(12) as ex:
        res = [r for rs in ex.map(job, jobs, chunksize=1) for r in rs]
    pickle.dump(res, open(sys.argv[1], "wb"))
    print(f"docling tables {len(res)} in {time.time() - t:.0f} s; errors {sum(1 for r in res if r.get('err'))}")
