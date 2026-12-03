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


class Docs:
    """Lazily opens the same PDF in each library only when a method needs it."""

    def __init__(self, path: str):
        self.path = path
        self._plumber = self._pdfium = self._mupdf = None
        self._page_cache: dict = {}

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


def load_pdfplumber(page):
    """Our page reader on a pdfplumber Page (MediaBox frame), for the
    reader comparison. The library itself reads with pdfium only."""
    from tablefind.loader import MIN_SEG, PageData, Word
    pd = PageData(float(page.width), float(page.height),
                  rotation=int(page.rotation or 0))
    for w in page.extract_words(keep_blank_chars=False, use_text_flow=False):
        pd.words.append(Word(w["x0"], w["top"], w["x1"], w["bottom"], w["text"]))
    for e in page.edges:
        b = (e["x0"], e["top"], e["x1"], e["bottom"])
        if e.get("orientation") == "h" and b[2] - b[0] > MIN_SEG:
            pd.hsegs.append(b)
        elif e.get("orientation") == "v" and b[3] - b[1] > MIN_SEG:
            pd.vsegs.append(b)
    pd.n_chars = len(page.chars)
    pd.n_images = len(page.images)
    return pd


def crop_shift(pdf, index):  # (dx, dy) MediaBox-top-left -> CropBox-top-left
    from tablefind.loader import visible_box
    page = pdf[index]
    try:
        mx0, my0, mx1, my1 = page.get_mediabox()
        cx0, cy0, cx1, cy1 = visible_box(page)
    finally:
        page.close()
    return (mx0 - cx0, cy1 - my1)


def _shift(docs: "Docs", i: int, preds):
    """pdfplumber-based outputs are MediaBox-relative; move them into the
    CropBox frame every other method and the ground truth use."""
    dx, dy = crop_shift(docs.pdfium, i)
    if dx == 0 and dy == 0:
        return preds
    out = []
    for p in preds:
        b = p[0]
        out.append(((b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy),) + tuple(p[1:]))
    return out


# ----------------------------------------------------------------- ours
def _align(docs: Docs, i: int, extra: dict, reader: str, name: str):
    from tablefind.loader import load_pdfium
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


def load_views(docs, i):
    """The page as the shipped code reads it, one view for each direction its
    text runs in (tablefind.ocr.read_views); TABLEFIND_WORDS picks where the
    words come from (pdf, auto, image or scan; default pdf). Kept per page so
    the rows-and-columns step does not OCR it a second time."""
    import os
    from tablefind.ocr import read_views
    key = (docs.path, i)
    if docs._page_cache.get("key") != key:
        words = os.environ.get("TABLEFIND_WORDS", "pdf")
        docs._page_cache = {"key": key, "views": read_views(docs.pdfium, i, words)}
    return docs._page_cache["views"]


def load_page(docs, i):
    """The main view of `load_views`."""
    return load_views(docs, i)[0]


def m_align_nn(docs, i, extra):
    """Hybrid: alignment/MDL candidates and net boxes pooled, each described
    by the alignment features plus what the net thinks of that box. The
    LightGBM rescorer (align_nn_lgbm) picks among them. Candidates of every
    view of the page are pooled, with boxes on the page; `docs._page_cache
    ["where"]` keeps each one's (view index, box in the view)."""
    from tablefind.pipeline import view_candidates
    t0 = time.perf_counter()
    views = load_views(docs, i)
    t1 = time.perf_counter()
    cands = view_candidates(views, _net())
    out = [(pb, s, f) for _, _, pb, s, f in cands]
    docs._page_cache["where"] = [(vi, b) for vi, b, _, _, _ in cands]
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
WITH_EXTRA = {"align", "align_plumber", "nn", "align_nn"}

METHODS = {
    "align": m_align,
    "align_plumber": m_align_plumber,
    "nn": m_nn,
    "align_nn": m_align_nn,
    "pdfplumber": m_pdfplumber,
    "pymupdf": m_pymupdf,
    "camelot_lattice": m_camelot_lattice,
    "camelot_stream": m_camelot_stream,
}
