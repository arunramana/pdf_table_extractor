"""Table Transformer fallback for rows and columns (optional, last resort).

Microsoft's Table Transformer (TATR v1.1, structure recognition; Smock et al.,
PubTables-1M) finds rows, columns and spanning cells in a picture of a table.
It is much slower than tablefind's own rows and columns (a few hundred ms per
table on one CPU thread) and needs a 116 MB model, so it is never used unless
asked for, and then only on tables whose own reading looks unsure
(`structure.read_table(..., fallback=...)`).

The words still come from the page (text layer or OCR); the model only says
where rows, columns and spanning cells are. The model file is not shipped in
the package: make it once with `train/export_tatr.py` (needs PyTorch and
transformers) and point TABLEFIND_TATR at it, or put it at
~/.cache/tablefind/tatr_structure.onnx.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np

from ._util import onnx_session

LABELS = ("table", "column", "row", "header", "projected_row_header", "spanning")
THRESH = 0.5          # class score to keep an object (the official structure thresholds)
MAX_SIDE = 1000       # TATR structure models were trained on crops resized to <= 1000 px
PAD = 10.0            # points of white around the table box in the crop
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

_SESSION = None
_PATH: Optional[Path] = None   # set by use_model (TableFinder(tatr_model=...))


def model_path() -> Path:
    """use_model's path, else $TABLEFIND_TATR, else ~/.cache/tablefind/tatr_structure.onnx."""
    if _PATH is not None:
        return _PATH
    p = os.environ.get("TABLEFIND_TATR")
    return Path(p) if p else Path.home() / ".cache" / "tablefind" / "tatr_structure.onnx"


def use_model(path) -> None:
    """Read the Table Transformer from `path` from now on."""
    global _PATH, _SESSION
    path = Path(path)
    if path != _PATH:
        _PATH, _SESSION = path, None


def session():
    """The ONNX session, or None when the model file or onnxruntime is missing."""
    global _SESSION
    if _SESSION is None:
        try:
            p = model_path()
            if not p.exists():
                raise FileNotFoundError(p)
            _SESSION = onnx_session(p, int(os.environ.get("TABLEFIND_TATR_THREADS", "1")))
        except Exception:  # noqa: BLE001 - no fallback then
            _SESSION = False
    return _SESSION or None


def available() -> bool:
    return session() is not None


def detect(img: np.ndarray):
    """Objects in a gray table image: [(label, score, (x0, y0, x1, y1) in pixels)]."""
    s = session()
    h, w = img.shape
    x = (np.repeat((img.astype(np.float32) / 255.0)[..., None], 3, axis=2) - MEAN) / STD
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)
    mask = np.ones((1, h, w), np.int64)
    logits, boxes = s.run(None, {"pixel_values": x, "pixel_mask": mask})
    z = logits[0] - logits[0].max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    lab = p[:, :-1].argmax(axis=1)
    sc = p[np.arange(len(lab)), lab]
    out = []
    for (cx, cy, bw, bh), l, q in zip(boxes[0], lab, sc):
        if q >= THRESH:
            out.append((LABELS[l], float(q), ((cx - bw / 2) * w, (cy - bh / 2) * h,
                                              (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return out


def _nms_1d(objs, a: int, b: int, thr: float = 0.5):
    """Rows (a, b = 1, 3: y) or columns (0, 2: x): drop one of two that overlap
    by more than `thr` of the smaller, keeping the surer; sorted by position."""
    kept = []
    for o in sorted(objs, key=lambda o: -o[1]):
        lo, hi = o[2][a], o[2][b]
        ok = True
        for k in kept:
            klo, khi = k[2][a], k[2][b]
            inter = min(hi, khi) - max(lo, klo)
            if inter > thr * min(hi - lo, khi - klo):
                ok = False
                break
        if ok:
            kept.append(o)
    return sorted(kept, key=lambda o: o[2][a] + o[2][b])


def _bounds(objs, a: int, b: int):
    """Cut points between neighbouring rows (or columns): the middle of the gap or overlap."""
    return [(objs[k][2][b] + objs[k + 1][2][a]) / 2 for k in range(len(objs) - 1)]


def _index(v: float, cuts) -> int:
    return int(np.searchsorted(cuts, v))


def grid_from_objects(objs, words, to_img):
    """(text, colspan, rowspan) rows from TATR objects and the table's words.
    `to_img(x, y)` maps page points to the image's pixels."""
    rows = _nms_1d([o for o in objs if o[0] == "row"], 1, 3)
    cols = _nms_1d([o for o in objs if o[0] == "column"], 0, 2)
    if not rows or not cols or not words:
        return None
    rc, cc = _bounds(rows, 1, 3), _bounds(cols, 0, 2)
    R, C = len(rows), len(cols)
    cell = {}
    for w in words:
        x, y = to_img((w.x0 + w.x1) / 2, (w.top + w.bottom) / 2)
        cell.setdefault((_index(y, rc), _index(x, cc)), []).append(w)
    # spanning cells and projected row headers: rectangles of grid cells
    owner = {}
    spans = []
    for o in sorted((o for o in objs if o[0] in ("spanning", "projected_row_header")), key=lambda o: -o[1]):
        x0, y0, x1, y1 = o[2]
        if o[0] == "projected_row_header":
            x0, x1 = -1e9, 1e9
        rs = [r for r in range(R) if _overlap(rows[r][2][1], rows[r][2][3], y0, y1) > 0.5]
        cs = [c for c in range(C) if _overlap(cols[c][2][0], cols[c][2][2], x0, x1) > 0.5]
        if not rs or not cs or len(rs) * len(cs) < 2:
            continue
        r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
        if any((r, c) in owner for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)):
            continue
        k = len(spans)
        spans.append((r0, r1, c0, c1))
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                owner[r, c] = k

    def text_of(ws):
        return " ".join(w.text for w in _reading_order(ws)).strip()

    # drop rows and columns without any word (a span's words count for all its cells)
    used_r, used_c = set(), set()
    for (r, c), ws in cell.items():
        if (r, c) in owner:
            r0, r1, c0, c1 = spans[owner[r, c]]
            used_r.update(range(r0, r1 + 1)); used_c.update(range(c0, c1 + 1))
        else:
            used_r.add(r); used_c.add(c)
    keep_r = [r for r in range(R) if r in used_r]
    keep_c = [c for c in range(C) if c in used_c]
    ci = {c: i for i, c in enumerate(keep_c)}
    ri = {r: i for i, r in enumerate(keep_r)}
    out = []
    done = set()
    for r in keep_r:
        row = []
        for c in keep_c:
            if (r, c) in owner:
                k = owner[r, c]
                if k in done:
                    continue
                r0, r1, c0, c1 = spans[k]
                rr = [x for x in range(r0, r1 + 1) if x in ri]
                cc_ = [x for x in range(c0, c1 + 1) if x in ci]
                if rr[0] != r or cc_[0] != c:
                    continue
                done.add(k)
                ws = [w for rx in range(r0, r1 + 1) for cx in range(c0, c1 + 1) for w in cell.get((rx, cx), [])]
                row.append((text_of(ws), len(cc_), len(rr)))
            else:
                row.append((text_of(cell.get((r, c), [])), 1, 1))
        out.append(row)
    return out


def _reading_order(ws):
    """Words grouped into lines (centres within half a word height), top to bottom, left to right."""
    lines = []
    for w in sorted(ws, key=lambda w: (w.top + w.bottom) / 2):
        cy, h = (w.top + w.bottom) / 2, max(1.0, w.bottom - w.top)
        if lines and abs(cy - lines[-1][0]) <= 0.5 * h:
            lines[-1][1].append(w)
        else:
            lines.append([cy, [w]])
    return [w for _, ln in lines for w in sorted(ln, key=lambda w: w.x0)]


def _overlap(a0, a1, b0, b1) -> float:
    """Share of [a0, a1] inside [b0, b1]."""
    return max(0.0, min(a1, b1) - max(a0, b0)) / max(1e-6, a1 - a0)


def objects(doc, index: int, pd, box):
    """TATR objects for `box` on page `index` and the page-points -> pixels map,
    or (None, None) if the model is missing or the view is not upright."""
    if session() is None or getattr(pd, "turn", 0) != 0:
        return None, None
    from .ocr import render
    x0, t, x1, b = box
    side = max(x1 - x0, b - t) + 2 * PAD
    dpi = max(36, min(300, int(72 * MAX_SIDE / max(1.0, side))))
    r = render(doc, index, box, dpi=dpi, pad=PAD)
    if r.img.size == 0:
        return None, None
    return detect(r.img), (lambda x, y: ((x - r.x0) * r.scale, (y - r.top) * r.scale))


def read(doc, index: int, pd, box, P=None, found=None):
    """Grid of (text, colspan, rowspan) rows for `box` on page `index` (0-based)
    of `doc`, using the words of `pd`; None if the model is missing or finds
    no rows and columns. Upright views only (pd.turn == 0). `found`: the
    result of `objects`, when already at hand."""
    objs, to_img = found if found is not None else objects(doc, index, pd, box)
    if objs is None:
        return None
    if P is None:
        from . import structure_learned as L
        P = L.prep(pd, box)
    if P is None:
        return None
    # the words tablefind itself would place: leaders dropped, caption and footnote trimmed
    words = [w for ln in P["lines"] for w in ln if w.text.strip()]
    return grid_from_objects(objs, words, to_img)
