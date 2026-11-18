"""Every table finder we benchmark, behind one interface.

Each method takes an open-document handle and a 0-based page index and returns
a list of (box, score) with boxes as (x0, top, x1, bottom) in points from the
top-left of the MediaBox.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

warnings.filterwarnings("ignore")


def _plumber_offset(page):
    """pdfplumber reports coordinates relative to the cropbox in some cases;
    return the shift that maps them back to MediaBox top-left."""
    mb = page.mediabox if hasattr(page, "mediabox") else page.bbox
    bb = page.bbox
    return (bb[0] - mb[0], bb[1] - mb[1])


class Docs:
    """Lazily opens the same PDF in each library only when a method needs it."""

    def __init__(self, path: str):
        self.path = path
        self._plumber = self._pdfium = self._mupdf = None

    @property
    def plumber(self):
        if self._plumber is None:
            import pdfplumber
            self._plumber = pdfplumber.open(self.path)
        return self._plumber

    @property
    def pdfium(self):
        if self._pdfium is None:
            import pypdfium2 as pdfium
            self._pdfium = pdfium.PdfDocument(self.path)
        return self._pdfium

    @property
    def mupdf(self):
        if self._mupdf is None:
            import pymupdf
            self._mupdf = pymupdf.open(self.path)
        return self._mupdf

    def close(self):
        for d in (self._plumber, self._pdfium, self._mupdf):
            try:
                d is not None and d.close()
            except Exception:
                pass


def _shift(docs: "Docs", i: int, preds):
    """pdfplumber-based outputs are MediaBox-relative; move them into the
    CropBox frame every other method and the ground truth use."""
    from tablefind.loader import crop_shift
    dx, dy = crop_shift(docs.pdfium, i)
    if dx == 0 and dy == 0:
        return preds
    out = []
    for p in preds:
        b = p[0]
        out.append(((b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy),) + tuple(p[1:]))
    return out


# ----------------------------------------------------------------- ours
def m_rules_v1(docs: Docs, i: int):
    from guess_table import guess_tables
    page = docs.plumber.pages[i]
    out = []
    for c in guess_tables(page, i + 1):
        b = c.box
        out.append(((b.x0, b.top, b.x1, b.bottom), c.score))
    return _shift(docs, i, out)


def m_graph(docs: Docs, i: int, extra: dict):
    """Graph guesser on the fast pdfium loader. Also returns the candidates'
    features (for LightGBM) and the load/guess time split."""
    from tablefind.loader import load_pdfium
    from tablefind.graph import guess, feature_row
    t0 = time.perf_counter()
    pd = load_pdfium(docs.pdfium, i)
    t1 = time.perf_counter()
    cands = guess(pd)
    t2 = time.perf_counter()
    extra["graph_load_ms"] = (t1 - t0) * 1000
    extra["graph_guess_ms"] = (t2 - t1) * 1000
    extra["graph_cands"] = [(c.box, c.score, feature_row(c)) for c in cands]
    extra["page_size"] = (pd.width, pd.height)
    extra["n_words"] = len(pd.words)
    return [(c.box, c.score) for c in cands]


def m_graph_plumber(docs: Docs, i: int, extra: dict):
    """Same graph guesser on the slow pdfplumber loader, to split algorithm
    speed from parser speed."""
    from tablefind.loader import load_pdfplumber
    from tablefind.graph import guess, feature_row
    pd = load_pdfplumber(docs.plumber.pages[i])
    cands = guess(pd)
    extra["graph_plumber_cands"] = _shift(docs, i, [(c.box, c.score, feature_row(c)) for c in cands])
    return _shift(docs, i, [(c.box, c.score) for c in cands])


def _align(docs: Docs, i: int, extra: dict, reader: str, name: str):
    from tablefind.loader import load_pdfium, load_pdfplumber
    from tablefind.align import guess, feature_row
    t0 = time.perf_counter()
    pd = (load_pdfium(docs.pdfium, i) if reader == "pdfium"
          else load_pdfplumber(docs.plumber.pages[i]))
    t1 = time.perf_counter()
    cands = guess(pd)
    extra[f"{name}_load_ms"] = (t1 - t0) * 1000
    extra[f"{name}_guess_ms"] = (time.perf_counter() - t1) * 1000
    out = [(c.box, c.score, feature_row(c)) for c in cands]
    if reader != "pdfium":
        out = _shift(docs, i, out)
    extra[f"{name}_cands"] = out
    return [(b, s) for b, s, _ in out]


_NET = None


def _net():
    global _NET
    if _NET is None:
        from tablefind.nn import TableNet
        _NET = TableNet(threads=1)
    return _NET


def m_nn(docs, i, extra):
    """Small neural net on the layout map, boxes snapped to exact edges."""
    from tablefind.loader import load_pdfium
    t0 = time.perf_counter()
    pd = load_pdfium(docs.pdfium, i)
    t1 = time.perf_counter()
    boxes, _ = _net().boxes(pd)
    extra["nn_load_ms"] = (t1 - t0) * 1000
    extra["nn_guess_ms"] = (time.perf_counter() - t1) * 1000
    return boxes


def m_align_nn(docs, i, extra):
    """Hybrid: alignment/MDL candidates and net boxes pooled, each described
    by the alignment features plus what the net thinks of that box. The
    LightGBM rescorer (align_nn_lgbm) picks among them."""
    from tablefind.loader import load_pdfium
    from tablefind.align import guess, feature_row, FEATURES
    from tablefind.nn import box_prob
    t0 = time.perf_counter()
    pd = load_pdfium(docs.pdfium, i)
    t1 = time.perf_counter()
    net = _net()
    p = net.prob(pd)
    cands = guess(pd)
    out = []
    for c in cands:
        inner, ring = box_prob(p, c.box, pd)
        out.append((c.box, 0.5 * c.score + 0.5 * inner, feature_row(c) + [0.0, inner, ring, 0.0]))
    for b, s in net.boxes(pd, p=p)[0]:
        inner, ring = box_prob(p, b, pd)
        out.append((b, s, [0.0] * len(FEATURES) + [1.0, inner, ring, s]))
    extra["align_nn_load_ms"] = (t1 - t0) * 1000
    extra["align_nn_guess_ms"] = (time.perf_counter() - t1) * 1000
    extra["align_nn_cands"] = out
    return [(b, s) for b, s, _ in out]


def m_align(docs, i, extra):
    return _align(docs, i, extra, "pdfium", "align")


def m_align_plumber(docs, i, extra):
    return _align(docs, i, extra, "plumber", "align_plumber")


# ------------------------------------------------------------ baselines
def m_pdfplumber(docs: Docs, i: int):
    page = docs.plumber.pages[i]
    return _shift(docs, i, [(tuple(t.bbox), 1.0) for t in page.find_tables()])


def m_pymupdf(docs: Docs, i: int):
    page = docs.mupdf[i]
    # PyMuPDF reports in unrotated page space with top-left origin.
    tabs = page.find_tables()
    return [(tuple(t.bbox), 1.0) for t in tabs.tables]


def _camelot(docs: Docs, i: int, flavor: str):
    import camelot
    from tablefind.loader import visible_box
    cb = visible_box(docs.pdfium[i])
    tables = camelot.read_pdf(docs.path, pages=str(i + 1), flavor=flavor,
                              suppress_stdout=True)
    out = []
    for t in tables:
        x1, y1, x2, y2 = t._bbox  # PDF coords, bottom-left origin
        # PDF user space -> CropBox top-left
        out.append(((x1 - cb[0], cb[3] - y2, x2 - cb[0], cb[3] - y1), 1.0))
    return out


def m_camelot_lattice(docs, i):
    return _camelot(docs, i, "lattice")


def m_camelot_stream(docs, i):
    return _camelot(docs, i, "stream")


# Methods that take the per-page record and store candidates + features there.
WITH_EXTRA = {"graph", "graph_plumber", "align", "align_plumber", "nn", "align_nn"}

METHODS = {
    "rules_v1": m_rules_v1,
    "graph": m_graph,
    "graph_plumber": m_graph_plumber,
    "align": m_align,
    "align_plumber": m_align_plumber,
    "nn": m_nn,
    "align_nn": m_align_nn,
    "pdfplumber": m_pdfplumber,
    "pymupdf": m_pymupdf,
    "camelot_lattice": m_camelot_lattice,
    "camelot_stream": m_camelot_stream,
}
