"""Training data for fine-tuning the Table Transformer (tablefind/tatr.py).

Each sample is a table image, rendered the way tatr.read renders it (the table
box plus 10 pt, longest side 1,000 px, gray), and its objects in the TATR
classes: rows and columns (full width / height, touching), spanning cells,
projected row headers (a cell spanning the whole width). No column-header
boxes: tablefind does not use them.

Two sources, neither with benchmark pages:
  fintabnet   the FinTabNet training split (data/fintabnet_train), cell boxes
              from its own answer key;
  synth       made-up tables in the style of French geology reports (BRGM):
              ruled or not, multi-line cells, labels spanning rows, yes/no and
              number columns, grouped headers. See synth.py.

    python train/tatr_data.py fintabnet --out out/ft/fin --limit 3000
    python train/tatr_data.py synth --out out/ft/synth --n 4000
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "bench"), str(ROOT / "train")]

LABEL_ID = {"table": 0, "column": 1, "row": 2, "header": 3, "projected_row_header": 4, "spanning": 5}
PAD = 10.0
MAX_SIDE = 1000


def objects_from_cells(cells, box):
    """TATR objects (label, (x0, y0, x1, y1)) in page points from cells with
    row_nums, column_nums and the bbox of their text (None when empty)."""
    R = 1 + max(r for c in cells for r in c["row_nums"])
    C = 1 + max(k for c in cells for k in c["column_nums"])
    ys = [[] for _ in range(R)]
    xs = [[] for _ in range(C)]
    for c in cells:
        b = c.get("bbox")
        if not b:
            continue
        if len(c["row_nums"]) == 1:
            ys[c["row_nums"][0]].append((b[1], b[3]))
        if len(c["column_nums"]) == 1:
            xs[c["column_nums"][0]].append((b[0], b[2]))
    if any(not v for v in ys) or any(not v for v in xs):
        # a row or column with no single-span text: fill from spanning cells' share
        for c in cells:
            b = c.get("bbox")
            if not b:
                continue
            for r in c["row_nums"]:
                if not ys[r]:
                    n = len(c["row_nums"]); h = (b[3] - b[1]) / n; i = c["row_nums"].index(r)
                    ys[r].append((b[1] + i * h, b[1] + (i + 1) * h))
            for k in c["column_nums"]:
                if not xs[k]:
                    n = len(c["column_nums"]); w = (b[2] - b[0]) / n; i = c["column_nums"].index(k)
                    xs[k].append((b[0] + i * w, b[0] + (i + 1) * w))
    if any(not v for v in ys) or any(not v for v in xs):
        return None
    x0, t, x1, bt = box
    rr = [(min(a for a, _ in v), max(z for _, z in v)) for v in ys]
    cc = [(min(a for a, _ in v), max(z for _, z in v)) for v in xs]
    if any(rr[i][0] > rr[i + 1][0] for i in range(R - 1)) or any(cc[i][0] > cc[i + 1][0] for i in range(C - 1)):
        return None
    ycut = [t] + [(rr[i][1] + rr[i + 1][0]) / 2 for i in range(R - 1)] + [bt]
    xcut = [x0] + [(cc[i][1] + cc[i + 1][0]) / 2 for i in range(C - 1)] + [x1]
    objs = [("table", (x0, t, x1, bt))]
    objs += [("row", (x0, ycut[i], x1, ycut[i + 1])) for i in range(R)]
    objs += [("column", (xcut[k], t, xcut[k + 1], bt)) for k in range(C)]
    for c in cells:
        if len(c["row_nums"]) > 1 or len(c["column_nums"]) > 1:
            r0, r1 = min(c["row_nums"]), max(c["row_nums"])
            k0, k1 = min(c["column_nums"]), max(c["column_nums"])
            lab = "projected_row_header" if (k0 == 0 and k1 == C - 1 and r0 == r1) else "spanning"
            objs.append((lab, (xcut[k0], ycut[r0], xcut[k1 + 1], ycut[r1 + 1])))
    return objs


def to_sample(img, objs, x0, top, scale):
    """Image and objects in pixels -> (img, [(label id, cx, cy, w, h) normalised])."""
    H, W = img.shape
    out = []
    for lab, (a, b, c, d) in objs:
        px = [(a - x0) * scale, (b - top) * scale, (c - x0) * scale, (d - top) * scale]
        px = [min(max(px[0], 0), W), min(max(px[1], 0), H), min(max(px[2], 0), W), min(max(px[3], 0), H)]
        if px[2] - px[0] < 1 or px[3] - px[1] < 1:
            continue
        out.append((LABEL_ID[lab], (px[0] + px[2]) / 2 / W, (px[1] + px[3]) / 2 / H, (px[2] - px[0]) / W, (px[3] - px[1]) / H))
    return out


def _fin_one(job):
    import pypdfium2 as pdfium
    from tablefind.ocr import render
    t, out, k = job
    objs = objects_from_cells(t["cells"], t["box"])
    if objs is None:
        return None
    doc = pdfium.PdfDocument(t["pdf"])
    try:
        x0, tp, x1, bt = t["box"]
        side = max(x1 - x0, bt - tp) + 2 * PAD
        dpi = max(36, min(300, int(72 * MAX_SIDE / side)))
        r = render(doc, t["page"] - 1, t["box"], dpi=dpi, pad=PAD)
    finally:
        doc.close()
    lab = to_sample(r.img, objs, r.x0, r.top, r.scale)
    from PIL import Image
    name = f"fin_{k:05d}"
    Image.fromarray(r.img).save(Path(out) / f"{name}.png")
    return dict(name=name, labels=lab, group=t["group"])


def fintabnet(out, limit, workers):
    import train_structure as TS
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    idx = TS.fin_records(str(ROOT / "data/fintabnet_train/gt_fintabnet_original_train.jsonl"))
    tabs = TS.fin_tables(str(ROOT / "data/fintabnet_train/manifest.jsonl"), ROOT / "data", idx)
    rng = np.random.RandomState(0)
    rng.shuffle(tabs)
    tabs = tabs[:limit] if limit else tabs
    with ProcessPoolExecutor(workers) as ex:
        res = [r for r in ex.map(_fin_one, [(t, str(out), k) for k, t in enumerate(tabs)], chunksize=8) if r]
    json.dump(res, open(out / "labels.json", "w"))
    print("fintabnet samples", len(res), "of", len(tabs))


def _silver_one(job):
    """A table with an HTML answer key from another tool (Docling): words matched to its
    cells by text (train_structure.align), each cell's box = its words' boxes."""
    import os
    import pypdfium2 as pdfium
    os.environ["TABLEFIND_WORDS"] = "pdf"
    import train_structure as TS
    from methods import Docs, load_views
    from tablefind import structure_learned as L
    from tablefind.ocr import render
    rec, out, k = job
    docs = Docs(rec["pdf"])
    try:
        v = load_views(docs, rec["page"] - 1)[0]
        P = L.prep(v, rec["box"])
        if P is None:
            return None
        cells = TS.gt_cells(rec["docling"])
        if not cells:
            return None
        amap, rate = TS.align(P["lines"], cells)
        if rate < 0.9:
            return None
        boxes = {}
        for ln in P["lines"]:
            for w in ln:
                ci = amap.get(id(w))
                if ci is not None:
                    b = boxes.get(ci)
                    boxes[ci] = (w.x0, w.top, w.x1, w.bottom) if b is None else                         (min(b[0], w.x0), min(b[1], w.top), max(b[2], w.x1), max(b[3], w.bottom))
        for ci, c in enumerate(cells):
            c["bbox"] = boxes.get(ci)
        x0, t, x1, b = P["box"]
        objs = objects_from_cells(cells, (x0, t, x1, b))
        if objs is None:
            return None
        side = max(x1 - x0, b - t) + 2 * PAD
        dpi = max(36, min(300, int(72 * MAX_SIDE / side)))
        r = render(docs.pdfium, rec["page"] - 1, (x0, t, x1, b), dpi=dpi, pad=PAD)
    finally:
        docs.close()
    from PIL import Image
    name = f"sil_{k:05d}"
    Image.fromarray(r.img).save(Path(out) / f"{name}.png")
    return dict(name=name, labels=to_sample(r.img, objs, r.x0, r.top, r.scale), group=rec["pdf"])


def silver(src, out, which, workers):
    import pickle
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    R = [r for r in pickle.load(open(src, "rb")) if r.get("docling")]
    if which == "agree":
        R = [r for r in R if max((r.get("s_ours") or [0, 0])[1], (r.get("s_tatr") or [0, 0])[1]) >= 0.95]
    with ProcessPoolExecutor(workers) as ex:
        res = [x for x in ex.map(_silver_one, [(r, str(out), k) for k, r in enumerate(R)], chunksize=2) if x]
    json.dump(res, open(out / "labels.json", "w"))
    print("silver samples", len(res), "of", len(R))


def _synth_one(job):
    import synth
    out, k = job
    img, objs = synth.make(np.random.RandomState(1000 + k))
    lab = to_sample(img, objs, 0.0, 0.0, 1.0)
    from PIL import Image
    name = f"syn_{k:05d}"
    Image.fromarray(img).save(Path(out) / f"{name}.png")
    return dict(name=name, labels=lab, group="synth")


def synthetic(out, n, workers):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_synth_one, [(str(out), k) for k in range(n)], chunksize=16))
    json.dump(res, open(out / "labels.json", "w"))
    print("synthetic samples", len(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("fintabnet", "synth", "silver"))
    ap.add_argument("--src", help="silver: agree.pkl from train/experiments/brgm_extra_agree.py")
    ap.add_argument("--which", default="agree", choices=("agree", "all"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.what == "fintabnet":
        fintabnet(a.out, a.limit, a.workers)
    elif a.what == "silver":
        silver(a.src, a.out, a.which, a.workers)
    else:
        synthetic(a.out, a.n, a.workers)
