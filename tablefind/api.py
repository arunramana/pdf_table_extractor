"""Public API.

    from tablefind import find_tables

    for t in find_tables("report.pdf"):
        print(t.page, t.box, t.score)
        print(t.html)          # <table><tr><td>...</td></tr>...</table>
        print(t.rows)          # [["Revenue", "1,234", ...], ...]

Boxes are (x0, top, x1, bottom) in PDF points, measured from the top-left
corner of the visible page (the CropBox).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import pypdfium2 as pdfium

from .loader import PageData
from .nn import TableNet
from .orient import view_box_to_page
from .pipeline import select, view_candidates, wrong_way
from .structure import read_table, to_html

RESCORER_PATH = Path(__file__).with_name("rescorer_lgbm.txt")
# scan mode with the pixel detector: candidates carry DET_FEATURES too
SCAN_RESCORER_PATH = Path(__file__).with_name("rescorer_scan_lgbm.txt")
METHODS = ("hybrid", "nn")

PdfSource = Union[str, "os.PathLike[str]", bytes, pdfium.PdfDocument]


@dataclass
class Table:
    page: int                                   # 1-based page number
    box: tuple[float, float, float, float]     # (x0, top, x1, bottom), points
    score: float                                # 0..1, how sure we are
    source: str = "pdf"                         # where the words came from: "pdf" or "image"
    cells: list[list[tuple[str, int, int]]] = field(repr=False, default_factory=list)
    """Grid of rows; each cell is (text, colspan, rowspan). As in HTML, a cell
    covered by a rowspan from the row above is not repeated in its own row."""
    rotation: int = 0
    """Degrees (0, 90, 180 or 270, counter-clockwise) the table was turned to
    read it upright: 0 for a table whose text runs across the page as
    stored, 90 or 270 for a sideways one, 180 for one upside down."""

    @property
    def html(self) -> str:
        return to_html(self.cells)

    @property
    def rows(self) -> list[list[str]]:
        """Plain grid of strings; a spanning cell's text sits in its top-left
        position and the positions it covers are empty."""
        out: list[list[str]] = []
        taken: dict[tuple[int, int], bool] = {}
        for ri, row in enumerate(self.cells):
            r: list[str] = []
            for text, span, rspan in row:
                while taken.get((ri, len(r))):
                    r.append("")
                c0 = len(r)
                r.append(text)
                r.extend([""] * (span - 1))
                for dr in range(1, rspan):
                    for dc in range(span):
                        taken[ri + dr, c0 + dc] = True
            while taken.get((ri, len(r))):
                r.append("")
            out.append(r)
        return out


class TableFinder:
    """Loads the models once; call `find` for each document or page.

    method="hybrid" (default) pools alignment and neural-net candidates and
    picks among them with the shipped LightGBM rescorer. method="nn" uses the
    net's boxes alone and does not need LightGBM.

    words says where the words come from (OCR needs `pip install tablefind[ocr]`):
      "auto" (default)  the PDF's text layer; a picture with no text in it
                        is rendered and read with OCR, and a scanned page
                        is read as "scan" reads it (below).
                        Without the OCR extra such areas are skipped.
      "pdf"             the text layer only, never OCR.
      "image"           as "auto", then every table found is rendered and
                        its cells are read from the image (for PDFs whose
                        text layer is wrong or garbled).
      "scan"            ignore the text layer and read from pixels, in two
                        stages: a small net (detect.py) boxes the tables on
                        a 72-dpi copy of the page, then only those areas,
                        padded, are straightened, turned upright and read
                        with OCR. TABLEFIND_SCAN=page reads the whole page.
      fallback          True: on tables whose own rows and columns look unsure,
                        ("all": on every table, a little more accurate, slower)
                        also run Microsoft's Table Transformer (tatr.py) and
                        keep its grid when a small model expects it to be
                        better. Slower (about 0.8 s for each table it runs
                        on) and needs the model file; default off
                        (TABLEFIND_FALLBACK=1 turns it on).
      fill_words        True: on scanned pages, let a small language model
                        (fillin.py) correct OCR words read with low confidence
                        (numbers: format only, never digits). Needs the model
                        file; default off (TABLEFIND_FILL=1 turns it on).
    """

    def __init__(self, method: str = "hybrid", min_score: float = 0.5, threads: int = 1,
                 words: str = "auto", ocr_engine: str = "rapidocr", dpi: int = 200,
                 fallback: Union[bool, str, None] = None, fill_words: Optional[bool] = None):
        from .ocr import ENGINES, WORDS
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, not {method!r}")
        if words not in WORDS:
            raise ValueError(f"words must be one of {WORDS}, not {words!r}")
        if ocr_engine not in ENGINES:
            raise ValueError(f"ocr_engine must be one of {ENGINES}, not {ocr_engine!r}")
        self.words, self.ocr_engine, self.dpi = words, ocr_engine, dpi
        if words == "auto" and not _have_ocr(ocr_engine):
            self.words = "pdf"   # no OCR installed: born-digital pages still work
        elif words in ("image", "scan") and not _have_ocr(ocr_engine):
            raise ImportError(f"words={words!r} needs OCR: pip install tablefind[ocr]")
        self.method = method
        self.min_score = min_score
        env = os.environ.get("TABLEFIND_FALLBACK", "0")
        self.fallback = ({"1": True, "all": "all"}.get(env, False)) if fallback is None else fallback
        self.fill_words = os.environ.get("TABLEFIND_FILL", "0") == "1" if fill_words is None else fill_words
        self.net = TableNet(threads=threads)
        self._rescorer = None
        self._scan_rescorer = None
        if method == "hybrid":
            if not RESCORER_PATH.exists():
                raise FileNotFoundError(
                    f"{RESCORER_PATH.name} is missing; reinstall tablefind or use method='nn'")
            import lightgbm as lgb
            self._rescorer = lgb.Booster(model_file=str(RESCORER_PATH))
        from . import structure_learned
        structure_learned.models()  # load once here, not inside the first table

    def find_on_page(self, pd: PageData) -> list[tuple[tuple, float]]:
        """Final (box, score) pairs on one loaded page (or view), best first."""
        return [(b, s) for _, b, s in self.find_in_views([pd])]

    def find_in_views(self, views: Sequence[PageData]) -> list[tuple[int, tuple, float]]:
        """Final tables over the views of one page (`ocr.read_views`), as
        (view index, box in that view, score), best first. Candidates of
        every view are pooled and compared on the page."""
        preds, where = [], []
        if self.method == "nn":
            bad = wrong_way(views)
            for vi, pd in enumerate(views):
                for b, s in self.net.boxes(pd)[0]:
                    pb = view_box_to_page(pd, b)
                    if not bad(vi, pb):
                        preds.append((pb, s))
                        where.append((vi, b))
        else:
            cands = view_candidates(views, self.net)
            if not cands:
                return []
            import numpy as np
            X = np.array([c[4] for c in cands])
            prob = self._rescore(X)
            preds = [(c[2], float(p)) for c, p in zip(cands, prob)]
            where = [(c[0], c[1]) for c in cands]
        keep = select(preds, self.min_score)
        out = [(where[k][0], where[k][1], preds[k][1]) for k in keep]
        return sorted(out, key=lambda x: -x[2])

    def _rescore(self, X):
        """Rescorer probabilities; rows with the detector's features use the
        scan rescorer (or, if it is missing, the plain one without them)."""
        from .pipeline import FEATURES
        if X.shape[1] == len(FEATURES):
            return self._rescorer.predict(X)
        if self._scan_rescorer is None and SCAN_RESCORER_PATH.exists():
            import lightgbm as lgb
            self._scan_rescorer = lgb.Booster(model_file=str(SCAN_RESCORER_PATH))
        if self._scan_rescorer is not None:
            return self._scan_rescorer.predict(X)
        return self._rescorer.predict(X[:, :len(FEATURES)])

    def load(self, doc: pdfium.PdfDocument, pno: int) -> PageData:
        """Page `pno` (1-based) read as `self.words` says (its main view)."""
        return self.load_views(doc, pno)[0]

    def load_views(self, doc: pdfium.PdfDocument, pno: int) -> list[PageData]:
        """Page `pno` (1-based) read as `self.words` says: one view for each
        direction its text runs in, the main one first (`ocr.read_views`)."""
        from .ocr import read_views
        return read_views(doc, pno - 1, self.words, self.ocr_engine, self.dpi)

    def find_on_loaded(self, doc: pdfium.PdfDocument, pno: int, pd: Optional[PageData] = None,
                       _log: Optional[list] = None) -> list[Table]:
        """Tables on page `pno` (1-based) of an open document."""
        from .ocr import table_pages
        views = self.load_views(doc, pno) if pd is None else [pd]
        found = self.find_in_views(views)
        srcs = [views[vi] for vi, _, _ in found]
        if self.words == "image" and found:   # render the tables' area once per view, read it
            for vi in sorted({vi for vi, _, _ in found}):
                idx = [i for i, f in enumerate(found) if f[0] == vi]
                for i, src in zip(idx, table_pages(doc, pno - 1, views[vi], [found[i][1] for i in idx],
                                                   self.dpi, self.ocr_engine)):
                    srcs[i] = src
        out = []
        for (vi, box, score), src in zip(found, srcs):
            if self.fill_words and _mostly_ocr(src, box):
                from .fillin import fill_table_words
                fill_table_words(src, box)
            ctx = None
            n_log = len(_log) if _log is not None else 0
            if self.fallback:
                ctx = (doc, pno - 1, "all" if self.fallback == "all" else "unsure", _log)
            tbox, grid = read_table(src, box, fallback=ctx)
            how = "image" if _mostly_ocr(src, tbox) else "pdf"
            out.append(Table(pno, tuple(view_box_to_page(src, tbox)), score, how, grid,
                             90 * views[vi].turn))
            if _log is not None and len(_log) > n_log:
                _log[-1]["table"] = out[-1]
        return out

    def find(self, pdf: PdfSource, pages: Optional[Iterable[int]] = None) -> list[Table]:
        """All tables in `pdf` (a path, bytes or an open PdfDocument).
        `pages` are 1-based; default is every page."""
        own = not isinstance(pdf, pdfium.PdfDocument)
        doc = pdfium.PdfDocument(os.fspath(pdf) if isinstance(pdf, os.PathLike) else pdf) if own else pdf
        try:
            numbers: Sequence[int] = list(pages) if pages is not None else range(1, len(doc) + 1)
            out = []
            log = [] if self.fallback else None
            for pno in numbers:
                if not 1 <= pno <= len(doc):
                    raise IndexError(f"page {pno} out of range 1..{len(doc)}")
                out += self.find_on_loaded(doc, pno, _log=log)
            if log:   # tables that share a layout in this document are read alike
                from .tatr_select import share
                for r in share(log):
                    if "table" in r:
                        r["table"].cells = r["tatr"] if r["use"] else r["ours"]
            return out
        finally:
            if own:
                doc.close()


def _have_ocr(engine: str) -> bool:
    import importlib.util
    if engine == "rapidocr":
        return importlib.util.find_spec("rapidocr") is not None
    import shutil
    return importlib.util.find_spec("pytesseract") is not None and shutil.which("tesseract") is not None


def _mostly_ocr(pd: PageData, box) -> bool:
    from .ocr import _inside
    inside = [w.ocr for w in pd.words if _inside(w, box)]
    return bool(inside) and sum(inside) * 2 > len(inside)


_DEFAULT: dict[tuple, TableFinder] = {}


def find_tables(pdf: PdfSource, pages: Optional[Iterable[int]] = None,
                method: str = "hybrid", min_score: float = 0.5, words: str = "auto",
                fallback: Union[bool, str, None] = None, fill_words: Optional[bool] = None) -> list[Table]:
    """Find every table in a PDF and read its rows and columns.

    `words` is where the words come from; `fallback` and `fill_words` turn on
    the optional Table Transformer and language-model steps; see `TableFinder`.
    The models are loaded on first use and kept for later calls.
    """
    key = (method, min_score, words, fallback, fill_words)
    if key not in _DEFAULT:
        _DEFAULT[key] = TableFinder(method, min_score, words=words, fallback=fallback, fill_words=fill_words)
    return _DEFAULT[key].find(pdf, pages)
