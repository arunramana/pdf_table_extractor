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

from .loader import PageData, load_pdfium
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
    """

    def __init__(self, method: str = "hybrid", min_score: float = 0.5, threads: int = 1):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, not {method!r}")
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
                pd = load_pdfium(doc, pno - 1)
                for box, score in self.find_on_page(pd):
                    tbox, grid = read_table(pd, box)
                    out.append(Table(pno, tuple(tbox), score, grid))
            return out
        finally:
            if own:
                doc.close()


_DEFAULT: dict[tuple, TableFinder] = {}


def find_tables(pdf: PdfSource, pages: Optional[Iterable[int]] = None,
                method: str = "hybrid", min_score: float = 0.5) -> list[Table]:
    """Find every table in a PDF and read its rows and columns.

    The models are loaded on first use and kept for later calls.
    """
    key = (method, min_score)
    if key not in _DEFAULT:
        _DEFAULT[key] = TableFinder(method, min_score)
    return _DEFAULT[key].find(pdf, pages)
