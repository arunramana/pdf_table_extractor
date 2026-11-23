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
from .pipeline import hybrid_candidates, select
from .structure import read_table, to_html

RESCORER_PATH = Path(__file__).with_name("rescorer_lgbm.txt")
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
      "auto" (default)  the PDF's text layer; a scanned page, or a picture
                        with no text in it, is rendered and read with OCR.
                        Without the OCR extra such areas are skipped.
      "pdf"             the text layer only, never OCR.
      "image"           as "auto", then every table found is rendered and
                        its cells are read from the image (for PDFs whose
                        text layer is wrong or garbled).
      "scan"            ignore the text layer: read the whole rendered page.
    """

    def __init__(self, method: str = "hybrid", min_score: float = 0.5, threads: int = 1,
                 words: str = "auto", ocr_engine: str = "rapidocr", dpi: int = 200):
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
        self.net = TableNet(threads=threads)
        self._rescorer = None
        if method == "hybrid":
            if not RESCORER_PATH.exists():
                raise FileNotFoundError(
                    f"{RESCORER_PATH.name} is missing; reinstall tablefind or use method='nn'")
            import lightgbm as lgb
            self._rescorer = lgb.Booster(model_file=str(RESCORER_PATH))
        from . import structure_learned
        structure_learned.models()  # load once here, not inside the first table

    def find_on_page(self, pd: PageData) -> list[tuple[tuple, float]]:
        """Final (box, score) pairs on one loaded page, best first."""
        if self.method == "nn":
            preds, _ = self.net.boxes(pd)
        else:
            cands = hybrid_candidates(pd, self.net)
            if not cands:
                return []
            import numpy as np
            prob = self._rescorer.predict(np.array([f for _, _, f in cands]))
            preds = [(b, float(p)) for (b, _, _), p in zip(cands, prob)]
        keep = select(preds, self.min_score)
        return sorted((preds[k] for k in keep), key=lambda x: -x[1])

    def load(self, doc: pdfium.PdfDocument, pno: int) -> PageData:
        """Page `pno` (1-based) read as `self.words` says."""
        from .ocr import read_page
        return read_page(doc, pno - 1, self.words, self.ocr_engine, self.dpi)

    def find_on_loaded(self, doc: pdfium.PdfDocument, pno: int, pd: Optional[PageData] = None) -> list[Table]:
        """Tables on page `pno` (1-based) of an open document."""
        from .ocr import table_pages
        if pd is None:
            pd = self.load(doc, pno)
        found = self.find_on_page(pd)
        srcs = [pd] * len(found)
        if self.words == "image" and found:   # render the tables' area once, read it
            srcs = table_pages(doc, pno - 1, pd, [b for b, _ in found], self.dpi, self.ocr_engine)
        out = []
        for (box, score), src in zip(found, srcs):
            tbox, grid = read_table(src, box)
            how = "image" if _mostly_ocr(src, tbox) else "pdf"
            out.append(Table(pno, tuple(tbox), score, how, grid))
        return out

    def find(self, pdf: PdfSource, pages: Optional[Iterable[int]] = None) -> list[Table]:
        """All tables in `pdf` (a path, bytes or an open PdfDocument).
        `pages` are 1-based; default is every page."""
        own = not isinstance(pdf, pdfium.PdfDocument)
        doc = pdfium.PdfDocument(os.fspath(pdf) if isinstance(pdf, os.PathLike) else pdf) if own else pdf
        try:
            numbers: Sequence[int] = list(pages) if pages is not None else range(1, len(doc) + 1)
            out = []
            for pno in numbers:
                if not 1 <= pno <= len(doc):
                    raise IndexError(f"page {pno} out of range 1..{len(doc)}")
                out += self.find_on_loaded(doc, pno)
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
                method: str = "hybrid", min_score: float = 0.5, words: str = "auto") -> list[Table]:
    """Find every table in a PDF and read its rows and columns.

    `words` is where the words come from; see `TableFinder`.
    The models are loaded on first use and kept for later calls.
    """
    key = (method, min_score, words)
    if key not in _DEFAULT:
        _DEFAULT[key] = TableFinder(method, min_score, words=words)
    return _DEFAULT[key].find(pdf, pages)
