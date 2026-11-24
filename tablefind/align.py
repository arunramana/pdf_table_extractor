"""Table guesser built on sequence alignment and minimum description length.

Idea
----
1. Every text line becomes a short "signature": its cells, each with a left
   edge, right edge and centre (and whether it holds a number).
2. Neighbouring lines are aligned with Needleman-Wunsch, the dynamic program
   used to line up DNA. Cells pair up when they share an edge; a cell with no
   partner is a gap (an empty table cell), which costs a little but is allowed.
   Lines whose alignment scores well are chained into a run; chaining the
   matched cells across the run gives the columns for free.
3. Each run is scored by minimum description length (MDL): how many bits does
   it take to write down where every cell starts and ends
     (a) as free-flowing lines: every edge written out on its own, versus
     (b) as a grid: write C column positions once, then for each line only
         "which columns are present" plus a small correction per cell.
   A table is exactly the region where (b) is much cheaper than (a). The saving
   in bits is the score, so there is no hand-tuned weight list.

Financial-statement details handled up front: dot leaders ("Revenue ......")
are treated as empty space, and a lone "$" is glued to the number after it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from statistics import median

from .geometry import UnionFind, area, iou, overlap_small, union_all
from .layout import (CAPTION_RE, Cand, FEATURES as LAYOUT_FEATURES, describe,
                     ruled_groups, split_cells, text_lines)
from .loader import PageData, Word

LEADER_RE = re.compile(r"^[.…·_\-\s]{3,}$")
NUMLIKE_RE = re.compile(r"^[\$€£(]*[-–+]?[\d.,]+%?\)?$|^[-–—]+$")
CURRENCY = {"$", "€", "£", "("}

QUANT = 1.0          # position quantum for MDL, in points
GAP_COST = 0.35      # Needleman-Wunsch penalty for an unmatched cell
HEADER_MAX = 3       # header lines that may be pulled in above a table body
HEADER_GAP = 1.3     # max gap (in line heights) to the next header line
HEADER_RULED_GAP = 1.3  # ...when a horizontal rule sits in that gap


@dataclass
class ACell:
    x0: float
    top: float
    x1: float
    bottom: float
    nwords: int
    numeric: bool
    line: int

    @property
    def xc(self):
        return (self.x0 + self.x1) / 2

    @property
    def box(self):
        return (self.x0, self.top, self.x1, self.bottom)


# --------------------------------------------------------------------------
# 1. Line signatures
# --------------------------------------------------------------------------
def _clean_line(ln: list[Word]) -> list[Word]:
    out: list[Word] = []
    for w in ln:
        if LEADER_RE.match(w.text):
            continue  # dot leaders are visual filler: treat as empty space
        t = w.text.rstrip(".")
        if len(t) >= 3 and set(t) <= {"."}:
            continue
        if out and out[-1].text in CURRENCY and w.x0 - out[-1].x1 < 12:
            p = out.pop()
            w = Word(p.x0, min(p.top, w.top), w.x1, max(p.bottom, w.bottom), p.text + w.text,
                     w.ocr, w.base, w.asc)
        out.append(w)
    return out


def _space_width(lines: list[list[Word]], lh: float) -> float:
    gaps = []
    for ln in lines:
        for a, b in zip(ln, ln[1:]):
            g = b.x0 - a.x1
            if 0 < g < 2 * lh:
                gaps.append(g)
    if len(gaps) < 20:
        return 0.3 * lh
    return median(gaps)


def signatures(lines: list[list[Word]], lh: float, sp_max: float | None = None) -> list[list[ACell]]:
    """Split each line into cells at gaps wider than a few word spaces.

    sp_max caps the estimated word space. Without it, a tightly set table
    with one word per cell has no ordinary spaces to measure, so the "space"
    is the column gap itself and whole rows become one cell."""
    sp = _space_width(lines, lh)
    if sp_max is not None:
        sp = min(sp, sp_max)
    col_gap = max(2.5 * sp, 0.5 * lh)
    sigs = []
    for li, ln in enumerate(lines):
        cells: list[ACell] = []
        for w in ln:
            num = bool(NUMLIKE_RE.match(w.text))
            if cells and w.x0 - cells[-1].x1 < col_gap and not (num and cells[-1].numeric):
                c = cells[-1]
                c.x1 = max(c.x1, w.x1)
                c.top, c.bottom = min(c.top, w.top), max(c.bottom, w.bottom)
                c.nwords += 1
                c.numeric = c.numeric and num
            else:
                cells.append(ACell(w.x0, w.top, w.x1, w.bottom, 1, num, li))
        sigs.append(cells)
    return sigs


# --------------------------------------------------------------------------
# 2. Needleman-Wunsch alignment of two signatures
# --------------------------------------------------------------------------
def _pair_score(a: ACell, b: ACell, tol: float) -> float:
    d = min(abs(a.x0 - b.x0), abs(a.x1 - b.x1), abs(a.xc - b.xc))
    if d <= tol:
        s = 1.0 - 0.5 * d / tol
    else:
        # Ragged cells (e.g. right-aligned numbers of different widths):
        # accept a strong horizontal overlap as a weaker match.
        ov = min(a.x1, b.x1) - max(a.x0, b.x0)
        if ov <= 0 or ov < 0.6 * min(a.x1 - a.x0, b.x1 - b.x0):
            return -1e9
        s = 0.4
    if a.numeric and b.numeric:
        s += 0.2
    return s


def align(A: list[ACell], B: list[ACell], tol: float):
    """Global alignment. Returns (score, matched index pairs)."""
    m, n = len(A), len(B)
    S = [[0.0] * (n + 1) for _ in range(m + 1)]
    T = [[0] * (n + 1) for _ in range(m + 1)]  # 0 diag, 1 up, 2 left
    for i in range(1, m + 1):
        S[i][0] = -GAP_COST * i
        T[i][0] = 1
    for j in range(1, n + 1):
        S[0][j] = -GAP_COST * j
        T[0][j] = 2
    for i in range(1, m + 1):
        ai = A[i - 1]
        Si, Sp = S[i], S[i - 1]
        for j in range(1, n + 1):
            d = Sp[j - 1] + _pair_score(ai, B[j - 1], tol)
            u = Sp[j] - GAP_COST
            l = Si[j - 1] - GAP_COST
            if d >= u and d >= l:
                Si[j], T[i][j] = d, 0
            elif u >= l:
                Si[j], T[i][j] = u, 1
            else:
                Si[j], T[i][j] = l, 2
    pairs = []
    i, j = m, n
    while i > 0 and j > 0:
        t = T[i][j]
        if t == 0:
            if _pair_score(A[i - 1], B[j - 1], tol) > 0:
                pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif t == 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return S[m][n], pairs


# --------------------------------------------------------------------------
# Runs of aligned lines -> candidate regions with columns
# --------------------------------------------------------------------------
def _tabular(cells: list[ACell]) -> bool:
    """A line that could be a table row: 2+ cells, at least one short or a number."""
    if len(cells) < 2:
        return False
    return any(c.numeric or c.nwords <= 3 for c in cells)


def runs(sigs: list[list[ACell]], line_tops, line_bots, lh: float, pw: float):
    tol = max(2.0, 0.5 * lh)
    n = len(sigs)
    ok = [False] * n          # line k links to the next tabular line
    link_pairs: dict[int, tuple[int, list]] = {}
    for k in range(n):
        if not _tabular(sigs[k]):
            continue
        # look ahead up to 3 lines: allows single-cell section labels or
        # wrapped text between rows
        for step in (1, 2, 3):
            j = k + step
            if j >= n or line_tops[j] - line_bots[k] > 3.0 * lh:
                break
            if not _tabular(sigs[j]):
                continue
            score, pairs = align(sigs[k], sigs[j], tol)
            need = max(2, math.ceil(0.5 * min(len(sigs[k]), len(sigs[j]))))
            if len(pairs) >= need:
                ok[k] = True
                link_pairs[k] = (j, pairs)
            break
    # Chain links into runs, and matched cells into columns (union-find).
    uf_lines = UnionFind(n)
    for k, (j, _) in link_pairs.items():
        uf_lines.union(k, j)
    out = []
    for grp in uf_lines.groups():
        tab = [k for k in grp if _tabular(sigs[k])]
        if len(tab) < 3:
            continue
        lo, hi = min(grp), max(grp)
        cells = [c for k in range(lo, hi + 1) for c in sigs[k]]
        idx = {id(c): i for i, c in enumerate(cells)}
        ucol = UnionFind(len(cells))
        for k in grp:
            if k in link_pairs:
                j, pairs = link_pairs[k]
                for a, b in pairs:
                    ucol.union(idx[id(sigs[k][a])], idx[id(sigs[j][b])])
        columns = [g for g in ucol.groups() if len({cells[i].line for i in g}) >= 2]
        if len(columns) < 2:
            continue
        out.append({"lines": (lo, hi), "cells": cells, "columns": columns})
    return _join_runs(sorted(out, key=lambda r: r["lines"][0]), sigs,
                      line_tops, line_bots, lh, tol)


def _anchors(r):
    cs = r["cells"]
    out = []
    for g in r["columns"]:
        xs = [cs[i] for i in g]
        out.append((median(c.x0 for c in xs), median(c.x1 for c in xs)))
    return out


def _join_runs(rs, sigs, line_tops, line_bots, lh, tol):
    """A table is often cut by a section label, a subtotal rule or a blank
    line. Re-join consecutive runs when their columns line up and only short
    lines sit between them."""
    if len(rs) < 2:
        return rs
    out = [rs[0]]
    for r in rs[1:]:
        p = out[-1]
        lo_gap_ok = line_tops[r["lines"][0]] - line_bots[p["lines"][1]] < 6 * lh
        between = range(p["lines"][1] + 1, r["lines"][0])
        short = all(sum(c.nwords for c in sigs[k]) <= 12 for k in between) and len(between) <= 4
        A, B = _anchors(p), _anchors(r)
        hits = sum(1 for a in A if any(abs(a[0] - b[0]) <= tol or abs(a[1] - b[1]) <= tol for b in B))
        if lo_gap_ok and short and hits >= max(2, 0.5 * min(len(A), len(B))):
            cells = p["cells"] + [c for k in between for c in sigs[k]] + r["cells"]
            off1 = len(p["cells"]) + sum(len(sigs[k]) for k in between)
            cols = [list(g) for g in p["columns"]]
            for g in r["columns"]:
                rb = _anchors({"cells": r["cells"], "columns": [g]})[0]
                tgt = next((ci for ci, a in enumerate(A)
                            if abs(a[0] - rb[0]) <= tol or abs(a[1] - rb[1]) <= tol), None)
                moved = [i + off1 for i in g]
                if tgt is None:
                    cols.append(moved)
                else:
                    cols[tgt].extend(moved)
            out[-1] = {"lines": (p["lines"][0], r["lines"][1]), "cells": cells, "columns": cols}
        else:
            out.append(r)
    return out


# --------------------------------------------------------------------------
# 3. Minimum description length score
# --------------------------------------------------------------------------
def _bits_pos(width: float) -> float:
    return math.log2(max(2.0, width / QUANT))


def _bits_residual(d: float) -> float:
    # Elias-gamma-like cost of a small integer offset (in quanta) plus sign.
    k = int(abs(d) / QUANT)
    return 1.0 + 2 * math.floor(math.log2(k + 1)) + 1.0


def mdl(cells: list[ACell], columns: list[list[int]], lines: range) -> dict:
    """Bits to describe all cell edges as free text vs as a grid."""
    if not cells:
        return {"free": 0.0, "grid": 0.0, "saving": 0.0, "ratio": 0.0}
    x0 = min(c.x0 for c in cells)
    x1 = max(c.x1 for c in cells)
    pb = _bits_pos(x1 - x0)
    nlines = len(lines)

    # (a) free text: each line says how many cells it has, then 2 edges each.
    free = 0.0
    per_line: dict[int, list[ACell]] = {}
    for c in cells:
        per_line.setdefault(c.line, []).append(c)
    for li in lines:
        k = len(per_line.get(li, []))
        free += 2 * math.log2(k + 2) + 2 * pb * k

    # (b) grid: per column, its anchor type (2 bits) + position + width;
    # per line, a presence bit per column; per present cell a residual.
    in_col = {}
    for ci, g in enumerate(columns):
        for i in g:
            in_col[i] = ci
    grid = 0.0
    col_anchor = []
    for g in columns:
        cs = [cells[i] for i in g]
        best = None
        for name, f in (("l", lambda c: c.x0), ("r", lambda c: c.x1),
                        ("c", lambda c: c.xc)):
            vals = sorted(f(c) for c in cs)
            med = vals[len(vals) // 2]
            cost = sum(_bits_residual(v - med) for v in vals)
            if best is None or cost < best[0]:
                best = (cost, name, med)
        col_anchor.append(best)
        grid += 2 + 2 * pb  # anchor type, anchor position, typical width
        grid += best[0]     # residuals of every cell's anchor edge
        # the other edge of each cell: cell width relative to column width
        widths = sorted(c.x1 - c.x0 for c in cs)
        wm = widths[len(widths) // 2]
        grid += sum(_bits_residual(w - wm) for w in widths)
    grid += nlines * len(columns)  # presence bits
    # cells outside every column are written out as in free text
    for i, c in enumerate(cells):
        if i not in in_col:
            grid += 2 * pb + 1
    saving = free - grid
    return {"free": free, "grid": grid, "saving": saving,
            "ratio": saving / free if free > 0 else 0.0}


def _snap_cost_free(coords, known, tol, pb):
    """Free-text model: a coordinate may point at a known text edge, but rules
    share nothing with each other, so a new position is paid every time."""
    k = sorted(known)
    lk = math.log2(max(2, len(k)))
    return sum(lk if any(abs(v - s) <= tol for s in k) else pb for v in coords)


def _snap_cost(coords, known, tol, pb):
    """Bits to write `coords` given a set of positions both models already know.
    Each coordinate either points at a known/shared position (log2 of how many
    there are) or, the first time a new position appears, pays for it in full."""
    snaps = sorted(known)
    new = 0
    for v in sorted(coords):
        if not any(abs(v - s) <= tol for s in snaps):
            snaps.append(v)
            new += 1
    return new * pb + len(coords) * math.log2(max(2, len(snaps)))


def rule_bits(box, pd: PageData, sigs, lh: float) -> float:
    """Bits saved by describing the drawn rules inside `box` as part of the
    grid instead of one by one. Free text: every rule costs 3 positions.
    Grid: rule ends and rule positions re-use the table's own edges (box sides,
    cell edges, line tops/bottoms), so ruled tables compress well."""
    x0, top, x1, bot = box
    e = 3.0
    hs = [h for h in pd.hsegs if top - e <= h[1] <= bot + e
          and min(h[2], x1) - max(h[0], x0) > 0.5 * (h[2] - h[0])]
    vs = [v for v in pd.vsegs if x0 - e <= v[0] <= x1 + e
          and min(v[3], bot) - max(v[1], top) > 0.5 * (v[3] - v[1])]
    n = len(hs) + len(vs)
    if n == 0:
        return 0.0
    pb_x = _bits_pos(x1 - x0)
    pb_y = _bits_pos(bot - top)
    kx, ky = {x0, x1}, {top, bot}
    for cells in sigs:
        for c in cells:
            if c.x0 >= x0 - e and c.x1 <= x1 + e and c.top >= top - e and c.bottom <= bot + e:
                kx.update((c.x0, c.x1))
                ky.update((c.top, c.bottom))
    tol = max(2.0, 0.3 * lh)
    xs = [h[0] for h in hs] + [h[2] for h in hs] + [v[0] for v in vs]
    ys = [h[1] for h in hs] + [v[1] for v in vs] + [v[3] for v in vs]
    free = _snap_cost_free(xs, kx, tol, pb_x) + _snap_cost_free(ys, ky, tol, pb_y)
    grid = _snap_cost(xs, kx, tol, pb_x) + _snap_cost(ys, ky, tol, pb_y)
    return free - grid


# --------------------------------------------------------------------------
# Header absorption and the public entry point
# --------------------------------------------------------------------------
def _grow_header(box, sigs, lines_top, lines_bot, lo: int, lh: float, hsegs=()):
    """Column headers are often centred, multi-line and spanning, so they do
    not align with the body. Pull in up to 6 short lines right above; a
    horizontal rule between header and body does not stop the growth."""
    x0, top, x1, bot = box
    k = lo - 1
    added = 0
    while k >= 0 and added < HEADER_MAX:
        cs = sigs[k]
        gap = top - lines_bot[k]
        ruled = any(lines_bot[k] - 2 <= h[1] <= top + 2 and h[2] - h[0] > 0.5 * (x1 - x0)
                    for h in hsegs)
        if not cs or gap > (HEADER_RULED_GAP if ruled else HEADER_GAP) * lh:
            break
        cx0, cx1 = min(c.x0 for c in cs), max(c.x1 for c in cs)
        inside = cx0 >= x0 - 2 * lh and cx1 <= x1 + 2 * lh
        short = all(c.nwords <= 6 for c in cs)
        if not (inside and short):
            break
        top = min(top, lines_top[k])
        x0, x1 = min(x0, cx0), max(x1, cx1)
        k -= 1
        added += 1
    return (x0, top, x1, bot), added


FEATURES = LAYOUT_FEATURES + ["mdl_saving", "mdl_ratio", "mdl_free", "n_columns",
                             "num_cell_frac", "header_lines", "mdl_text", "mdl_rules"]


def guess(pd: PageData) -> list[Cand]:
    lh = median(w.bottom - w.top for w in pd.words) if pd.words else 10.0
    lines = [_clean_line(ln) for ln in text_lines(pd.words)]
    lines = [ln for ln in lines if ln]
    sigs = signatures(lines, lh)
    lines_top = [min(w.top for w in ln) for ln in lines]
    lines_bot = [max(w.bottom for w in ln) for ln in lines]

    raw: list[Cand] = []
    for r in runs(sigs, lines_top, lines_bot, lh, pd.width):
        lo, hi = r["lines"]
        cells = r["cells"]
        m = mdl(cells, r["columns"], range(lo, hi + 1))
        box = union_all(c.box for c in cells)
        box, hdr = _grow_header(box, sigs, lines_top, lines_bot, lo, lh, pd.hsegs)
        c = Cand(box, signals={"aligned"})
        c.feats.update(mdl_saving=m["saving"], mdl_ratio=m["ratio"], mdl_free=m["free"],
                       n_columns=len(r["columns"]),
                       num_cell_frac=sum(x.numeric for x in cells) / len(cells),
                       header_lines=hdr)
        raw.append(c)
    page_area = pd.width * pd.height
    for box, kind, h, v in ruled_groups(pd, lh):
        box = (max(0.0, box[0]), max(0.0, box[1]), min(pd.width, box[2]), min(pd.height, box[3]))
        if area(box) > 0.7 * page_area:
            continue  # page frame or background, not a table
        raw.append(Cand(box, signals={kind}))

    merged: list[Cand] = []
    for g in _merge_groups([c.box for c in raw]):
        c = Cand(_merged_box([raw[i] for i in g]))
        for i in g:
            c.signals |= raw[i].signals
            for k, v in raw[i].feats.items():
                c.feats[k] = max(c.feats.get(k, v), v)
        merged.append(c)

    # Layout features (tablefind.layout), computed with the plain gap splitter.
    cells_by_line = split_cells(lines, col_gap=1.2 * lh)
    captions = [union_all((w.x0, w.top, w.x1, w.bottom) for w in ln)
                for ln in lines if CAPTION_RE.match(" ".join(w.text for w in ln[:3]))]
    for c in merged:
        describe(c, pd, lines_top, cells_by_line, lh, captions)
        if "mdl_saving" not in c.feats:
            # ruled-only region: score its text with the same MDL yardstick
            lo = next((i for i, t in enumerate(lines_top) if t >= c.box[1] - 1), len(lines))
            hi = max([i for i, b in enumerate(lines_bot) if b <= c.box[3] + 1] or [lo])
            sub = [x for k in range(lo, hi + 1) if k < len(sigs) for x in sigs[k]
                   if x.x0 >= c.box[0] - 2 and x.x1 <= c.box[2] + 2]
            r = runs([[x for x in sigs[k] if x in sub] for k in range(len(sigs))],
                     lines_top, lines_bot, lh, pd.width)
            if r:
                best = max(r, key=lambda q: len(q["cells"]))
                m = mdl(best["cells"], best["columns"], range(*best["lines"]))
                ncol = len(best["columns"])
            else:
                m, ncol = {"saving": 0.0, "ratio": 0.0, "free": 0.0}, 0
            c.feats.update(mdl_saving=m["saving"], mdl_ratio=m["ratio"],
                           mdl_free=m["free"], n_columns=ncol, num_cell_frac=0.0,
                           header_lines=0)
        c.feats["mdl_text"] = c.feats["mdl_saving"]
        c.feats["mdl_rules"] = rule_bits(c.box, pd, sigs, lh)
        c.feats["mdl_saving"] = c.feats["mdl_text"] + c.feats["mdl_rules"]
        c.score = mdl_score(c)
    merged = [c for c in merged if c.feats["n_lines"] > 0]
    by_area = sorted(merged, key=lambda c: -area(c.box))
    for r_, c in enumerate(by_area):
        c.feats["rank_area"] = r_
        c.feats["n_page_cands"] = len(merged)
    return sorted(merged, key=lambda c: -c.score)


MERGE_RULED_SLACK = 1.3


def _merged_box(cands):
    """Box for guesses judged to be one table. A full drawn grid is the
    table's border, so its edges win. Otherwise text alignment knows where the
    cells are, and loose rules around them (which also enclose notes or
    titles) are trusted only when they hug the text."""
    text = [c.box for c in cands if "aligned" in c.signals]
    allb = union_all(c.box for c in cands)
    if not text or any("grid" in c.signals for c in cands):
        # A full grid (vertical and horizontal lines) is the table's border:
        # keep its edges, as annotators do.
        return allb
    tb = union_all(text)
    return allb if area(allb) <= MERGE_RULED_SLACK * area(tb) else tb


def _merge_groups(boxes):
    """Join guesses that describe the same table (IoU >= 0.3, or one mostly
    covers the other and they are of similar size). A big box that merely
    contains a small one (a section frame around a table) stays separate."""
    n = len(boxes)
    uf = UnionFind(n)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            if iou(a, b) >= 0.3:
                uf.union(i, j)
            elif overlap_small(a, b) > 0.6:
                big, small = (a, b) if area(a) >= area(b) else (b, a)
                if area(big) < 2.5 * area(small):
                    uf.union(i, j)
    return uf.groups()


def mdl_score(c: Cand) -> float:
    """Map total bits saved (text alignment + drawn rules) to 0..1.

    50 bits maps to 0.5: a region must save at least that much to be called a
    table. The cut-off was chosen on the dev pages only.
    """
    bits = c.feats["mdl_saving"]
    return 1.0 / (1.0 + math.exp(-(bits - 50.0) / 10.0))


def feature_row(c: Cand) -> list[float]:
    return [float(c.feats.get(k, 0)) for k in FEATURES]
