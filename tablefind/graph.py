"""Graph-based table guesser.

Everything is a connected-components problem solved with union-find, and every
"who is near whom" question is answered with a sort or a grid bucket instead of
comparing all pairs. So a page costs roughly O(n log n) in its words and lines.

Steps
  1. Rules:   drawn strokes that touch -> grids.  Long horizontal rules with
              the same left/right ends stacked above each other -> the
              top/middle/bottom rules of a research-paper ("booktabs") table.
  2. Text:    words -> text lines -> cells (split at wide gaps).
              Cells in nearby lines that share a left, right or centre edge are
              linked; linked cells form columns; columns that sit side by side
              over the same lines form a table.
  3. Merge:   overlapping guesses from 1 and 2 are joined into one box.
  4. Score:   a hand-set score (used as-is by the "graph" method) plus a
              feature vector the LightGBM rescorer learns from.
"""

from __future__ import annotations

import bisect
import re
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import median

from .geometry import (UnionFind, connect_near, merge_overlapping, union_all,
                       inter, area)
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
# Step 1: rules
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
# Step 2: aligned text
# --------------------------------------------------------------------------
def text_tables(cells_by_line: list[list[Cell]], pw: float, lh: float):
    tol = 0.6 * lh
    max_dy = 2.6 * lh
    nodes: list[Cell] = []
    for cells in cells_by_line:
        multi = len(cells) >= 2
        for c in cells:
            prose = c.nwords >= 6 and (c.x1 - c.x0) > 0.25 * pw
            if prose:
                continue
            if multi or c.nwords <= 4:
                nodes.append(c)
    if len(nodes) < 6:
        return []

    # Link cells that share an edge and sit in nearby lines.
    uf = UnionFind(len(nodes))
    for key in (lambda c: c.x0, lambda c: c.x1, lambda c: (c.x0 + c.x1) / 2):
        buckets: dict[int, list[int]] = defaultdict(list)
        for i, c in enumerate(nodes):
            buckets[int(key(c) // tol)].append(i)
        for b, members in buckets.items():
            pool = members + buckets.get(b + 1, [])
            pool.sort(key=lambda i: nodes[i].top)
            for x in range(len(pool)):
                ci = nodes[pool[x]]
                for y in range(x + 1, len(pool)):
                    cj = nodes[pool[y]]
                    if cj.top - ci.bottom > max_dy:
                        break
                    if cj.line != ci.line and abs(key(ci) - key(cj)) <= tol:
                        uf.union(pool[x], pool[y])

    # Each group is a column. Keep columns spanning 3+ lines.
    cols = []
    for g in uf.groups():
        lines = {nodes[i].line for i in g}
        if len(lines) >= 3:
            cols.append((g, lines, union_all(nodes[i].box for i in g)))
    if len(cols) < 2:
        return []

    # Join columns that sit side by side over the same lines.
    ucol = UnionFind(len(cols))
    order = sorted(range(len(cols)), key=lambda k: cols[k][2][1])
    for xi in range(len(order)):
        a = cols[order[xi]]
        for yi in range(xi + 1, len(order)):
            b = cols[order[yi]]
            if b[2][1] > a[2][3]:
                break  # sorted by top: no later column overlaps vertically
            shared = len(a[1] & b[1])
            if shared >= 2 and shared >= 0.3 * min(len(a[1]), len(b[1])):
                gap = max(a[2][0], b[2][0]) - min(a[2][2], b[2][2])
                if gap < 0.3 * pw:
                    ucol.union(order[xi], order[yi])

    out = []
    for g in ucol.groups():
        if len(g) < 2:
            continue
        idx = [i for k in g for i in cols[k][0]]
        lines = set().union(*(cols[k][1] for k in g))
        multi_lines = sum(1 for li in lines
                          if sum(1 for i in idx if nodes[i].line == li) >= 2)
        if multi_lines < 2:
            continue
        box = union_all(nodes[i].box for i in idx)
        out.append((box, len(g), len(lines)))
    return out


# --------------------------------------------------------------------------
# Steps 3 and 4: merge and describe
# --------------------------------------------------------------------------
FEATURES = [
    "w_frac", "h_frac", "area_frac", "aspect", "y_center", "x_center",
    "n_lines", "n_cells", "cells_per_line_med", "cells_per_line_max",
    "multi_line_frac", "words_per_cell", "digit_frac", "words_in_box_frac",
    "n_h", "n_v", "grid", "hrules", "booktabs", "text", "n_cols_text",
    "caption_above", "caption_below", "caption_dist", "lh", "n_page_words",
    "n_page_cands", "rank_area", "line_gap_cv", "pw", "ph", "n_images",
]


def _describe(c: Cand, pd: PageData, lines_top: list[float],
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


def _hand_score(f: dict) -> float:
    s = 0.0
    if f["grid"]:
        s += 0.55
    if f["booktabs"]:
        s += 0.45
    if f["hrules"]:
        s += 0.3
    if f["text"]:
        s += 0.35 + min(0.15, 0.02 * f["n_lines"])
    s += 0.15 * f["digit_frac"]
    if f["caption_above"] or f["caption_below"]:
        s += 0.15
    if f["n_lines"] < 2:
        s -= 0.4
    if f["words_per_cell"] > 6:
        s -= 0.3
    if f["multi_line_frac"] < 0.3:
        s -= 0.2
    return max(0.0, min(1.0, s))


def guess(pd: PageData) -> list[Cand]:
    """All candidate table boxes on one page, with hand score and features."""
    if pd.words:
        lh = median(w.bottom - w.top for w in pd.words) or 10.0
    else:
        lh = 10.0
    lines = text_lines(pd.words)
    cells_by_line = split_cells(lines, col_gap=1.2 * lh)
    lines_top = [min(w.top for w in ln) for ln in lines]
    captions = []
    for ln in lines:
        if CAPTION_RE.match(" ".join(w.text for w in ln[:3])):
            captions.append(union_all((w.x0, w.top, w.x1, w.bottom) for w in ln))

    raw: list[Cand] = []
    for box, kind, h, v in ruled_groups(pd, lh):
        raw.append(Cand(box, signals={kind}))
    for box, ncols, nlines in text_tables(cells_by_line, pd.width, lh):
        c = Cand(box, signals={"text"})
        c.feats["n_cols_text"] = ncols
        raw.append(c)

    # Merge heavily-overlapping guesses (sweep + union-find).
    merged: list[Cand] = []
    for g in merge_overlapping([c.box for c in raw], thresh=0.5):
        c = Cand(union_all(raw[i].box for i in g))
        for i in g:
            c.signals |= raw[i].signals
            c.feats["n_cols_text"] = max(c.feats.get("n_cols_text", 0),
                                         raw[i].feats.get("n_cols_text", 0))
        merged.append(c)

    for c in merged:
        _describe(c, pd, lines_top, cells_by_line, lh, captions)
        c.score = _hand_score(c.feats)
    by_area = sorted(merged, key=lambda c: -area(c.box))
    for r, c in enumerate(by_area):
        c.feats["rank_area"] = r
        c.feats["n_page_cands"] = len(merged)
    # Drop boxes with no text at all (borders, logos, charts' frames).
    merged = [c for c in merged if c.feats["n_lines"] > 0]
    return sorted(merged, key=lambda c: -c.score)


def feature_row(c: Cand) -> list[float]:
    return [float(c.feats.get(k, 0)) for k in FEATURES]
