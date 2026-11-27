"""Table boxes straight from page pixels, before any OCR: inference with
numpy + onnxruntime only (train/train_detector.py trains the net).

Scan mode uses it as its first stage. The page is rendered small (DPI, gray)
and a small U-Net paints two maps at a quarter of that resolution:

  0  inside a table
  1  the table's core: its box with a fifth (CORE) cut from each side

Each blob of core is one table. It is grown back out over the inside map,
cell by cell, so that two tables whose insides touch stay apart. The net was
trained on clean pages and on simulated scans (tilted, blurred, noisy, gray,
JPEG'd, 1-bit, sideways), so the boxes need no deskewing first. They are
coarse (4 points a cell): scan mode pads them, reads them with OCR, and lets
the usual table finder place the exact edges from the words.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .nn import components

DPI = 72             # page render for the net (1 pixel = 1 point)
STRIDE = 4           # output cells are STRIDE x STRIDE pixels
MULT = 32            # input sides are padded to a multiple of this
CORE = 0.2           # share of a table's width (height) cut from each side for its core
MAX_SIDE = 1600      # pages larger than this (pixels at DPI) are drawn smaller
THR = float(os.environ.get("TABLEFIND_DET_THR", "0.5"))        # inside map cut-off
CORE_THR = float(os.environ.get("TABLEFIND_DET_CORE", "0.5"))  # core map cut-off
MIN_CELLS = 12
TTA = os.environ.get("TABLEFIND_DET_TTA", "1") != "0"       # smallest core blob kept (cells)
MODEL_PATH = Path(os.environ.get("TABLEFIND_DET_MODEL") or Path(__file__).with_name("table_pixels.onnx"))


def grow(seeds: np.ndarray, region: np.ndarray, max_iter: int = 400) -> np.ndarray:
    """Labels of `seeds` (ints, 0 = none) spread over `region` one cell per
    step (4-neighbours), each cell taking the label that reaches it first."""
    lab = seeds.copy()
    for _ in range(max_iter):
        free = (lab == 0) & region
        if not free.any():
            break
        nb = np.zeros_like(lab)
        nb[1:] = lab[:-1]
        cand = nb
        nb = np.zeros_like(lab); nb[:-1] = lab[1:]; cand = np.where(cand > 0, cand, nb)
        nb = np.zeros_like(lab); nb[:, 1:] = lab[:, :-1]; cand = np.where(cand > 0, cand, nb)
        nb = np.zeros_like(lab); nb[:, :-1] = lab[:, 1:]; cand = np.where(cand > 0, cand, nb)
        new = free & (cand > 0)
        if not new.any():
            break
        lab[new] = cand[new]
    return lab


def decode(p_in: np.ndarray, p_core: np.ndarray, thr: float = THR, core_thr: float = CORE_THR,
           min_cells: int = MIN_CELLS):
    """Probability maps -> [((c0, r0, c1, r1) in cells, score)], best first."""
    seeds = np.zeros(p_in.shape, np.int32)
    n = 0
    for r0, c0, r1, c1, runs in components(p_core >= core_thr):
        if sum(e - s for _, s, e in runs) < min_cells:
            continue
        n += 1
        for r, s, e in runs:
            seeds[r, s:e] = n
    if n == 0:
        return []
    lab = grow(seeds, p_in >= thr)
    out = []
    for k in range(1, n + 1):
        rr, cc = np.nonzero(lab == k)
        score = float(np.sqrt(p_in[rr, cc].mean() * p_core[seeds == k].mean()))
        out.append(((int(cc.min()), int(rr.min()), int(cc.max()) + 1, int(rr.max()) + 1), score))
    return sorted(out, key=lambda x: -x[1])


class PixelDetector:
    def __init__(self, path: str | Path = MODEL_PATH, threads: int = 1):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name

    def maps(self, img: np.ndarray) -> np.ndarray:
        """[2, h/STRIDE, w/STRIDE] probabilities for a gray uint8 page image.
        With TTA, the mean of the page as it is and turned a quarter turn
        (sideways tables are found better that way)."""
        p = self._maps(img)
        if TTA:
            q = self._maps(np.ascontiguousarray(np.rot90(img, 1)))
            q = np.rot90(q, -1, axes=(1, 2))[:, : p.shape[1], : p.shape[2]]
            if q.shape == p.shape:
                p = (p + q) / 2
        return p

    def _maps(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape
        H, W = -(-h // MULT) * MULT, -(-w // MULT) * MULT
        x = np.full((1, 1, H, W), 1.0, np.float32)
        x[0, 0, :h, :w] = img / np.float32(255.0)
        logit = self.sess.run(None, {self.inp: x})[0][0]
        p = 1.0 / (1.0 + np.exp(-logit))
        return p[:, : -(-h // STRIDE), : -(-w // STRIDE)]

    def boxes_px(self, img: np.ndarray, **kw):
        """[((x0, top, x1, bottom) in pixels of img, score)]."""
        p = self.maps(img)
        return [((c0 * STRIDE, r0 * STRIDE, c1 * STRIDE, r1 * STRIDE), s)
                for (c0, r0, c1, r1), s in decode(p[0], p[1], **kw)]

    def page_boxes(self, doc, index: int, **kw):
        """[((x0, top, x1, bottom) in points on page `index`, score)] (the
        page's own frame, as `ocr.render` draws it)."""
        from .ocr import _page_info, render
        W, H, _ = _page_info(doc, index)
        dpi = DPI * min(1.0, MAX_SIDE / (max(W, H) * DPI / 72))
        r = render(doc, index, None, dpi)
        return [(r.to_page(*b), s) for b, s in self.boxes_px(r.img, **kw)]


_DET = None


def detector() -> PixelDetector:
    global _DET
    if _DET is None:
        _DET = PixelDetector()
    return _DET
