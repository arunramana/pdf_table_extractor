"""Page layout pieces shared by the table guessers: text lines, cells split
at wide gaps, groups of drawn rules, and the candidate description (feature
vector) the LightGBM rescorer learns from.

Every "who is near whom" question is answered with a sort, a grid bucket or
union-find instead of comparing all pairs, so a page costs about O(n log n).
"""

from __future__ import annotations

import bisect
import re
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import median

from .geometry import UnionFind, area, connect_near, inter, union_all
from .loader import PageData, Word

CAPTION_RE = re.compile(r"^\s*(table|tab\.|tbl\.)\s*[0-9IVXivx]+", re.IGNORECASE)
NUM_RE = re.compile(r"[0-9]")


@dataclass
class Cand:
    box: tuple[float, float, float, float]
    score: float = 0.0
    signals: set = field(default_factory=set)
    feats: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Text lines and cells
# --------------------------------------------------------------------------
@dataclass
class Cell:
    x0: float
    top: float
    x1: float
    bottom: float
    line: int
    nwords: int
    ndigit_words: int

    @property
    def box(self):
        return (self.x0, self.top, self.x1, self.bottom)


def text_lines(words: list[Word]) -> list[list[Word]]:
    """Sort by vertical centre and sweep: O(n log n)."""
    ws = sorted(words, key=lambda w: ((w.top + w.bottom) / 2, w.x0))
    lines: list[list[Word]] = []
    cur: list[Word] = []
    ctop = cbot = 0.0
    for w in ws:
        if cur:
            h = min(cbot - ctop, w.bottom - w.top)
            if min(cbot, w.bottom) - max(ctop, w.top) > 0.5 * h:
                cur.append(w)
                ctop, cbot = min(ctop, w.top), max(cbot, w.bottom)
                continue
            lines.append(sorted(cur, key=lambda w: w.x0))
        cur, ctop, cbot = [w], w.top, w.bottom
    if cur:
        lines.append(sorted(cur, key=lambda w: w.x0))
    return lines


def split_cells(lines: list[list[Word]], col_gap: float) -> list[list[Cell]]:
    out = []
    for li, ln in enumerate(lines):
        cells: list[Cell] = []
        for w in ln:
            dig = 1 if NUM_RE.search(w.text) else 0
            if cells and w.x0 - cells[-1].x1 < col_gap:
                c = cells[-1]
                c.x1 = max(c.x1, w.x1)
                c.top, c.bottom = min(c.top, w.top), max(c.bottom, w.bottom)
                c.nwords += 1
                c.ndigit_words += dig
            else:
                cells.append(Cell(w.x0, w.top, w.x1, w.bottom, li, 1, dig))
        out.append(cells)
    return out


# --------------------------------------------------------------------------
# Drawn rules: grids, stacks of horizontal rules, booktabs tables
# --------------------------------------------------------------------------
def ruled_groups(pd: PageData, lh: float):
    hs, vs = pd.hsegs, pd.vsegs
    segs = hs + vs
    nh = len(hs)
    out = []
    # (a) touching strokes -> grids / boxes
    for g in connect_near(segs, gap=3.0):
        h = sum(1 for i in g if i < nh)
        v = len(g) - h
        box = union_all(segs[i] for i in g)
        if area(box) < 400:
            continue
        if h >= 2 and v >= 2:
            out.append((box, "grid", h, v))
        elif h >= 3:
            out.append((box, "hrules", h, v))
    # (b) stacked horizontal rules sharing both ends (booktabs style)
    tol = max(3.0, 0.5 * lh)
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, s in enumerate(hs):
        if s[2] - s[0] < 40:  # short underlines are not table rules
            continue
        buckets[(int(s[0] // tol), int(s[2] // tol))].append(i)
    uf = UnionFind(len(hs))
    for (bx0, bx1), members in buckets.items():
        pool = []
        for dx0 in (-1, 0, 1):
            for dx1 in (-1, 0, 1):
                pool.extend(buckets.get((bx0 + dx0, bx1 + dx1), ()))
        pool = sorted(set(pool), key=lambda i: hs[i][1])
        for a, b in zip(pool, pool[1:]):
            sa, sb = hs[a], hs[b]
            if (abs(sa[0] - sb[0]) <= tol and abs(sa[2] - sb[2]) <= tol
                    and 0 < sb[1] - sa[1] < 40 * lh):
                uf.union(a, b)
    for g in uf.groups():
        if len(g) >= 2:
            box = union_all(hs[i] for i in g)
            if box[3] - box[1] > 1.5 * lh:
                out.append((box, "booktabs", len(g), 0))
    return out


# --------------------------------------------------------------------------
# Candidate description (features for the rescorer)
# --------------------------------------------------------------------------
FEATURES = [
    "w_frac", "h_frac", "area_frac", "aspect", "y_center", "x_center",
    "n_lines", "n_cells", "cells_per_line_med", "cells_per_line_max",
    "multi_line_frac", "words_per_cell", "digit_frac", "words_in_box_frac",
    "n_h", "n_v", "grid", "hrules", "booktabs", "text", "n_cols_text",
    "caption_above", "caption_below", "caption_dist", "lh", "n_page_words",
    "n_page_cands", "rank_area", "line_gap_cv", "pw", "ph", "n_images",
]


def describe(c: Cand, pd: PageData, lines_top: list[float],
              cells_by_line, lh: float, captions) -> None:
    x0, top, x1, bot = c.box
    pw, ph = pd.width, pd.height
    lo = bisect.bisect_left(lines_top, top - 1)
    hi = bisect.bisect_right(lines_top, bot + 1)
    n_lines = n_cells = words = digits = 0
    cpl = []
    tops = []
    for li in range(lo, hi):
        inside = [cl for cl in cells_by_line[li]
                  if cl.x0 >= x0 - 2 and cl.x1 <= x1 + 2]
        if not inside:
            continue
        n_lines += 1
        n_cells += len(inside)
        cpl.append(len(inside))
        tops.append(inside[0].top)
        words += sum(cl.nwords for cl in inside)
        digits += sum(cl.ndigit_words for cl in inside)
    gaps = [b - a for a, b in zip(tops, tops[1:])]
    if len(gaps) >= 2:
        m = sum(gaps) / len(gaps)
        cv = (sum((g - m) ** 2 for g in gaps) / len(gaps)) ** 0.5 / (m or 1)
    else:
        cv = 0.0
    n_h = sum(1 for s in pd.hsegs if inter((s[0], s[1] - 1, s[2], s[3] + 1), c.box) > 0)
    n_v = sum(1 for s in pd.vsegs if inter((s[0] - 1, s[1], s[2] + 1, s[3]), c.box) > 0)
    cap_above = cap_below = 0
    cap_dist = 999.0
    for cb in captions:
        if cb[2] < x0 - 50 or cb[0] > x1 + 50:
            continue
        if cb[3] <= top + 2 and top - cb[3] < 6 * lh:
            cap_above = 1
            cap_dist = min(cap_dist, top - cb[3])
        elif cb[1] >= bot - 2 and cb[1] - bot < 6 * lh:
            cap_below = 1
            cap_dist = min(cap_dist, cb[1] - bot)
    f = c.feats
    f.update(
        w_frac=(x1 - x0) / pw, h_frac=(bot - top) / ph,
        area_frac=area(c.box) / (pw * ph), aspect=(x1 - x0) / max(1, bot - top),
        y_center=(top + bot) / 2 / ph, x_center=(x0 + x1) / 2 / pw,
        n_lines=n_lines, n_cells=n_cells,
        cells_per_line_med=median(cpl) if cpl else 0,
        cells_per_line_max=max(cpl) if cpl else 0,
        multi_line_frac=(sum(1 for k in cpl if k >= 2) / len(cpl)) if cpl else 0,
        words_per_cell=words / max(1, n_cells), digit_frac=digits / max(1, words),
        words_in_box_frac=words / max(1, len(pd.words)),
        n_h=n_h, n_v=n_v, grid=int("grid" in c.signals),
        hrules=int("hrules" in c.signals), booktabs=int("booktabs" in c.signals),
        text=int("text" in c.signals), caption_above=cap_above,
        caption_below=cap_below, caption_dist=cap_dist, lh=lh,
        n_page_words=len(pd.words), line_gap_cv=cv, pw=pw, ph=ph,
        n_images=pd.n_images,
    )
    f.setdefault("n_cols_text", 0)
