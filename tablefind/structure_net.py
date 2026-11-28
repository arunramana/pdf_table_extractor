"""Rows and columns from a small neural net (ONNX, no PyTorch at run time).

The net looks at a table the way the PDF describes it, not at pixels: each
word is drawn as a filled box on a small canvas (one channel for all words,
one for numbers, one each for left and right word edges). The canvas is
scaled so a line of text is about LH_PX pixels high, which makes tables from
different PDFs look alike to the net.

It answers two questions with one value per pixel:
  * for each x: is this the whitespace between two columns?
  * for each y: is this the whitespace between two rows?

Trained on PubTables-1M's training split, then fine-tuned on a mix of
PubTables-1M and FinTabNet's training split (train/train_structure_net.py);
both are kept apart from the benchmark. The rest of the table step (cells,
spans, HTML) is shared with the other methods in structure.py.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

NET_FILE = Path(__file__).with_name("structure_net.onnx")
LH_PX = 6.0        # line height on the canvas, in pixels
MAX_SIDE = 512     # longest canvas side; bigger tables are scaled down
MULT = 4           # canvas sides are a multiple of this
NUMRE = re.compile(r"^[\$€£(]*[-–+]?[\d.,]+%?\)?$")
_SESSION = None


def canvas_scale(w_pt, h_pt, lh):
    s = LH_PX / max(lh, 1e-3)
    s = min(s, MAX_SIDE / max(w_pt, h_pt, 1e-3))
    W = int(np.ceil(max(w_pt * s, MULT) / MULT) * MULT)
    H = int(np.ceil(max(h_pt * s, MULT) / MULT) * MULT)
    return s, W, H


def rasterize(boxes, numeric, w_pt, h_pt, lh):
    """boxes: (n, 4) word boxes relative to the table's top-left, in points.
    Returns (canvas (4, H, W) float32, scale)."""
    s, W, H = canvas_scale(w_pt, h_pt, lh)
    x = np.zeros((4, H, W), np.float32)
    if len(boxes):
        b = np.asarray(boxes, np.float64) * s
        x0 = np.clip(np.floor(b[:, 0]).astype(int), 0, W - 1)
        x1 = np.clip(np.ceil(b[:, 2]).astype(int), 1, W)
        y0 = np.clip(np.floor(b[:, 1]).astype(int), 0, H - 1)
        y1 = np.clip(np.ceil(b[:, 3]).astype(int), 1, H)
        x1 = np.maximum(x1, x0 + 1)
        y1 = np.maximum(y1, y0 + 1)
        for i in range(len(b)):
            x[0, y0[i]:y1[i], x0[i]:x1[i]] = 1.0
            if numeric[i]:
                x[1, y0[i]:y1[i], x0[i]:x1[i]] = 1.0
            x[2, y0[i]:y1[i], x0[i]] = 1.0
            x[3, y0[i]:y1[i], x1[i] - 1] = 1.0
    return x, s


def session():
    """The ONNX session, or None if onnxruntime or the model file is missing."""
    global _SESSION
    if _SESSION is None:
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            _SESSION = ort.InferenceSession(str(NET_FILE), so, providers=["CPUExecutionProvider"])
        except Exception:  # noqa: BLE001 - caller falls back to another method
            _SESSION = False
    return _SESSION or None


def profiles(boxes, numeric, w_pt, h_pt, lh):
    """(row probability per canvas y, column probability per canvas x, scale)."""
    x, s = rasterize(boxes, numeric, w_pt, h_pt, lh)
    rl, cl = session().run(None, {"layout": x[None]})
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))  # noqa: E731
    return sig(rl[0]), sig(cl[0]), s


def runs(p, thr):
    """(start, end) index runs where p >= thr."""
    on = np.concatenate([[False], p >= thr, [False]])
    d = np.diff(on.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def layout(P, thr_cols=0.5, thr_rows=0.5):
    """Column separators (page x) and rows (lists of line indexes) for a table
    prepared by structure_learned.prep."""
    x0, t, x1, b = P["box"]
    lines, lh = P["lines"], P["lh"]
    ws = [w for ln in lines for w in ln]
    boxes = np.array([(w.x0 - x0, w.top - t, w.x1 - x0, w.bottom - t) for w in ws], np.float64).reshape(-1, 4)
    num = [bool(NUMRE.match(w.text)) for w in ws]
    pr, pc, s = profiles(boxes, num, x1 - x0, b - t, lh)

    # columns: centre of each run of "between columns"; a run must lie
    # between words (not in the left or right margin)
    lefts = min(w.x0 for w in ws) - x0
    rights = max(w.x1 for w in ws) - x0
    seps = []
    for a, z in runs(pc, thr_cols):
        c = (a + z) / 2 / s
        if lefts + 0.5 < c < rights - 0.5:
            seps.append(x0 + c)

    # rows: a new row starts where the gap between two lines is "between rows"
    rows = [[0]]
    for k in range(len(lines) - 1):
        bot = max(w.bottom for w in lines[k]) - t
        top = min(w.top for w in lines[k + 1]) - t
        lo, hi = bot * s, top * s
        if hi - lo < 2.0:  # look at least 2 canvas pixels around the gap
            mid = (lo + hi) / 2
            lo, hi = mid - 1.0, mid + 1.0
        a = int(np.clip(np.floor(lo), 0, len(pr) - 1))
        z = int(np.clip(np.ceil(hi), a + 1, len(pr)))
        if pr[a:z].max() >= thr_rows:
            rows.append([k + 1])
        else:
            rows[-1].append(k + 1)
    return seps, rows


def layout_blend(P, w=0.5, thr=0.5, probs=None):
    """Net and LightGBM together: each column gap and each row break is kept
    when the weighted mean of the two models' probabilities is >= thr.
    Column candidates are LightGBM's whitespace gaps; the net scores each by
    its highest "between columns" value inside the gap. w=0.5 was chosen on
    the dev pages only (results/structure_net_2026-11-20.md, re-checked
    after fine-tuning in results/structure_net_ft_2026-11-20.md)."""
    from . import structure_learned as L
    x0, t, x1, b = P["box"]
    lines, lh = P["lines"], P["lh"]
    ws = [wd for ln in lines for wd in ln]
    boxes = np.array([(q.x0 - x0, q.top - t, q.x1 - x0, q.bottom - t) for q in ws], np.float64).reshape(-1, 4)
    num = [bool(NUMRE.match(q.text)) for q in ws]
    pr, pc, s = profiles(boxes, num, x1 - x0, b - t, lh)
    cm, rm = L.models()

    cands = L.gutter_cands(P)
    seps = []
    if cands:
        pl = cm.predict(np.array([c[2] for c in cands]), num_threads=1)
        pn = []
        for a, z, _ in cands:
            i0 = int(np.clip(np.floor((a - x0) * s), 0, len(pc) - 1))
            i1 = int(np.clip(np.ceil((z - x0) * s), i0 + 1, len(pc)))
            pn.append(pc[i0:i1].max())
        pcol = w * np.array(pn) + (1 - w) * pl
        seps = L.pick_gutters(cands, pcol, thr)
        if probs is not None:
            probs["cols"] = pcol.tolist()
            probs["cands"] = [(a, z) for a, z, _ in cands]

    rows = [[0]]
    if len(lines) > 1:
        pl = rm.predict(np.array(L.row_pairs(P, seps)), num_threads=1)
        for k in range(len(lines) - 1):
            bot = max(q.bottom for q in lines[k]) - t
            top = min(q.top for q in lines[k + 1]) - t
            lo, hi = bot * s, top * s
            if hi - lo < 2.0:
                mid = (lo + hi) / 2
                lo, hi = mid - 1.0, mid + 1.0
            a = int(np.clip(np.floor(lo), 0, len(pr) - 1))
            z = int(np.clip(np.ceil(hi), a + 1, len(pr)))
            q = w * pr[a:z].max() + (1 - w) * pl[k]
            if probs is not None:
                probs.setdefault("rows", []).append(float(q))
            if q >= thr:
                rows.append([k + 1])
            else:
                rows[-1].append(k + 1)
    return seps, rows
