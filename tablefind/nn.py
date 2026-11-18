"""Small neural net table finder: inference with numpy + onnxruntime only.

The net never sees a rendered page. It sees a coarse *layout map* drawn from
the PDF's own words and lines (7 channels, 256 x 192 cells):

  0 word boxes          1 words that are numbers      2 horizontal rules
  3 vertical rules      4 wide gaps between words     5 x position  6 y position

and paints, for every cell, the chance that it lies inside a table. Connected
blobs of high chance become boxes, and each box is then snapped to the exact
edges of the words and rules it covers, so the coarse grid does not limit how
tight the box is.
"""

from __future__ import annotations

import re
from pathlib import Path
from statistics import median

import numpy as np

from .geometry import UnionFind
from .loader import PageData

H, W = 256, 192
CHANNELS = 7
NUM_RE = re.compile(r"^[\$€£(]*[-–+]?[\d.,]+%?\)?$")
MODEL_PATH = Path(__file__).with_name("table_net.onnx")


def rasterize(pd: PageData) -> np.ndarray:
    """Layout map of a page, float32 [CHANNELS, H, W]."""
    x = np.zeros((CHANNELS, H, W), dtype=np.float32)
    sx, sy = W / max(1.0, pd.width), H / max(1.0, pd.height)

    def rect(ch, x0, t, x1, b, val=1.0):
        # plain int/min/max: np.clip on scalars is ~10x slower
        c0 = min(max(int(x0 * sx), 0), W - 1)
        c1 = min(max(int(x1 * sx + 0.999), c0 + 1), W)
        r0 = min(max(int(t * sy), 0), H - 1)
        r1 = min(max(int(b * sy + 0.999), r0 + 1), H)
        x[ch, r0:r1, c0:c1] = val

    words = pd.words
    for w in words:
        rect(0, w.x0, w.top, w.x1, w.bottom)
        if NUM_RE.match(w.text):
            rect(1, w.x0, w.top, w.x1, w.bottom)
    for h in pd.hsegs:
        rect(2, h[0], h[1] - 0.5, h[2], h[1] + 0.5)
    for v in pd.vsegs:
        rect(3, v[0] - 0.5, v[1], v[0] + 0.5, v[3])
    # wide gaps inside a text line: the gutters between table columns
    if words:
        lh = median(w.bottom - w.top for w in words) or 10.0
        ws = sorted(words, key=lambda w: (round((w.top + w.bottom) / (2 * lh * 0.6)), w.x0))
        for a, b in zip(ws, ws[1:]):
            same = min(a.bottom, b.bottom) - max(a.top, b.top) > 0.5 * lh
            gap = b.x0 - a.x1
            if same and gap > 1.0 * lh:
                rect(4, a.x1, max(a.top, b.top), b.x0, min(a.bottom, b.bottom))
    x[5] = np.linspace(0, 1, W, dtype=np.float32)[None, :]
    x[6] = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    return x


def target_mask(pd: PageData, tables) -> np.ndarray:
    m = np.zeros((H, W), dtype=np.float32)
    sx, sy = W / max(1.0, pd.width), H / max(1.0, pd.height)
    for x0, t, x1, b in tables:
        c0, c1 = int(max(0, round(x0 * sx))), int(min(W, round(x1 * sx)))
        r0, r1 = int(max(0, round(t * sy))), int(min(H, round(b * sy)))
        m[r0:r1, c0:c1] = 1.0
    return m


# --------------------------------------------------------------------------
# Probability map -> boxes
# --------------------------------------------------------------------------
def components(mask: np.ndarray) -> list[tuple[int, int, int, int, list]]:
    """Connected blobs via run-length union-find. Returns (r0, c0, r1, c1, runs)."""
    runs = []   # (row, c0, c1)
    prev = []
    uf_parent: list[int] = []
    uf = None
    row_runs = []
    for r in range(mask.shape[0]):
        row = mask[r]
        if not row.any():
            row_runs.append([])
            continue
        d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        cur = []
        for s, e in zip(starts, ends):
            runs.append((r, int(s), int(e)))
            cur.append(len(runs) - 1)
        row_runs.append(cur)
    uf = UnionFind(len(runs))
    for r in range(1, len(row_runs)):
        a, b = row_runs[r - 1], row_runs[r]
        i = j = 0
        while i < len(a) and j < len(b):
            ra, rb = runs[a[i]], runs[b[j]]
            if ra[1] < rb[2] and rb[1] < ra[2]:
                uf.union(a[i], b[j])
            if ra[2] < rb[2]:
                i += 1
            else:
                j += 1
    out = []
    for g in uf.groups():
        rs = [runs[k] for k in g]
        out.append((min(x[0] for x in rs), min(x[1] for x in rs),
                    max(x[0] for x in rs) + 1, max(x[2] for x in rs), rs))
    return out


def snap(box, pd: PageData):
    """Shrink/grow a coarse box to the exact edges of the words whose centres
    fall inside it and of the rules that run along its border."""
    x0, t, x1, b = box
    inside = [w for w in pd.words
              if x0 <= (w.x0 + w.x1) / 2 <= x1 and t <= (w.top + w.bottom) / 2 <= b]
    if not inside:
        return box
    nx0 = min(w.x0 for w in inside)
    nt = min(w.top for w in inside)
    nx1 = max(w.x1 for w in inside)
    nb = max(w.bottom for w in inside)
    tol_x = 1.5 * (pd.width / W)
    tol_y = 1.5 * (pd.height / H)
    # rules just outside the text (table borders) belong to the table
    for h in pd.hsegs:
        if h[2] - h[0] > 0.5 * (nx1 - nx0) and nx0 - 3 * tol_x <= h[0] <= nx0 + 3 * tol_x + (nx1 - nx0) * 0.5:
            if nt - 3 * tol_y <= h[1] < nt:
                nt = h[1]
            if nb < h[1] <= nb + 3 * tol_y:
                nb = h[1]
    for v in pd.vsegs:
        if v[3] - v[1] > 0.5 * (nb - nt):
            if nx0 - 3 * tol_x <= v[0] < nx0:
                nx0 = v[0]
            if nx1 < v[0] <= nx1 + 3 * tol_x:
                nx1 = v[0]
    return (nx0, nt, nx1, nb)


class TableNet:
    def __init__(self, path: str | Path = MODEL_PATH, threads: int = 1):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def prob(self, pd: PageData) -> np.ndarray:
        x = rasterize(pd)[None]
        logit = self.sess.run(None, {self.inp: x})[0][0, 0]
        return 1.0 / (1.0 + np.exp(-logit))

    def boxes(self, pd: PageData, thr: float = 0.5, min_cells: int = 20, p=None):
        if p is None:
            p = self.prob(pd)
        sx, sy = pd.width / W, pd.height / H
        out = []
        for r0, c0, r1, c1, runs in components(p >= thr):
            n = sum(e - s for _, s, e in runs)
            if n < min_cells:
                continue
            score = float(np.mean(np.concatenate([p[r, s:e] for r, s, e in runs])))
            coarse = (c0 * sx, r0 * sy, c1 * sx, r1 * sy)
            out.append((snap(coarse, pd), score))
        return out, p


def box_prob(p: np.ndarray, box, pd: PageData) -> tuple[float, float]:
    """Mean net probability inside a box, and inside a 2-cell ring around it
    (a real table is high inside and low just outside)."""
    sx, sy = W / max(1.0, pd.width), H / max(1.0, pd.height)
    c0, c1 = int(max(0, box[0] * sx)), int(min(W, np.ceil(box[2] * sx)))
    r0, r1 = int(max(0, box[1] * sy)), int(min(H, np.ceil(box[3] * sy)))
    if c1 <= c0 or r1 <= r0:
        return 0.0, 0.0
    inner = float(p[r0:r1, c0:c1].mean())
    R0, R1 = max(0, r0 - 2), min(H, r1 + 2)
    C0, C1 = max(0, c0 - 2), min(W, c1 + 2)
    outer = p[R0:R1, C0:C1]
    # float() before dividing: numpy 2 would keep float32 here (NEP 50),
    # numpy 1 promoted to float64; this gives the same value under both.
    ring = float(outer.sum() - p[r0:r1, c0:c1].sum()) / max(1, outer.size - (r1 - r0) * (c1 - c0))
    return inner, ring
