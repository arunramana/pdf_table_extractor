"""Rows and columns: turn a found table box into a grid of cells (HTML).

The column gaps and row breaks are chosen by two learned models voting
together: a small net trained on PubTables-1M (structure_net.py) and two
LightGBM models trained on FinTabNet (structure_learned.py). This module
turns their choice into cells: stacked values are split, wrapped header lines
joined, each line is split into cells at wide gaps (same splitter as
align.py), a cell covering several column bands becomes a colspan, and in a
ruled table a cell the row rule does not close becomes a rowspan.

Works from the PDF's own words and drawn lines, like the rest of tablefind.
"""

from __future__ import annotations

import os
import re

import html as _html

from .loader import PageData, Word


def _drop_spaced_leaders(ln: list[Word]) -> list[Word]:
    """Remove runs of 3+ lone dots (". . . . ."), which _clean_line keeps
    because each dot is its own word."""
    dot = [w.text in (".", "·", "…") for w in ln]
    keep = [True] * len(ln)
    i = 0
    while i < len(ln):
        if dot[i]:
            j = i
            while j < len(ln) and dot[j]:
                j += 1
            if j - i >= 3:
                for k in range(i, j):
                    keep[k] = False
            i = j
        else:
            i += 1
    return [w for w, k in zip(ln, keep) if k]


def _words_in(pd: PageData, box, pad=1.0) -> list[Word]:
    x0, t, x1, b = box
    return [w for w in pd.words
            if x0 - pad <= (w.x0 + w.x1) / 2 <= x1 + pad and t - pad <= (w.top + w.bottom) / 2 <= b + pad]


def _rules_in(pd: PageData, box, lh):
    x0, t, x1, b = box
    w, h = x1 - x0, b - t
    vs = sorted({round(v[0], 1) for v in pd.vsegs
                 if x0 - 3 <= v[0] <= x1 + 3 and min(v[3], b) - max(v[1], t) > 0.5 * h})
    hs = sorted({round(s[1], 1) for s in pd.hsegs
                 if t - 3 <= s[1] <= b + 3 and min(s[2], x1) - max(s[0], x0) > 0.5 * w})
    return vs, hs


def read_table(pd: PageData, box, method: str = "blend", fallback=None):
    """(box, grid). The box is trimmed when a caption above or a footnote
    below was caught inside it; the grid is rows of (text, colspan, rowspan).

    Like HTML, a cell that a rowspan from above already covers is left out of
    its row. method="blend" (default, and what tablefind ships) keeps a column
    gap or row break when the mean of the net's and LightGBM's probabilities
    is at least 0.5; method="net" uses the net alone (structure_net.py) and
    method="learned" the two LightGBM models alone (structure_learned.py).
    Both are kept for comparisons; the hand-written rules that used to be the
    fallback are in train/structure_rules.py.

    fallback=(doc, page index[, "all" or "unsure"[, log]]): when our own reading
    looks unsure (or always, with "all"), also ask the
    Table Transformer (tatr.py) and use its rows and columns if a small model
    (tatr_select.py) expects them to be better. Needs the TATR model file;
    without it, or with method other than "blend", nothing changes.
    """
    from . import structure_learned as L
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, not {method!r}")
    P = L.prep(pd, box)
    if P is None:
        return tuple(box), []
    lines = P["lines"]
    probs = {}
    if method == "learned":
        seps, rows = L.layout(P)
    else:
        from . import structure_net as N
        seps, rows = N.layout_blend(P, probs=probs) if method == "blend" else N.layout(P)
    grid = finish(pd, box, P, seps, rows)
    if fallback is not None and method == "blend":
        grid = _tatr_fallback(fallback, pd, box, P, probs, grid)
    x0, t, x1, b = box
    if P["trimmed"][0]:
        t = max(t, min(w.top for w in lines[0]) - 1.0)
    if P["trimmed"][1]:
        b = min(b, max(w.bottom for w in lines[-1]) + 1.0)
    return (x0, t, x1, b), grid


METHODS = ("blend", "net", "learned")


HEADER_JOIN = {"0": False, "join": "join", "both": True}.get(os.environ.get("TABLEFIND_HEADER_JOIN", "caption"), "caption")
CAPTION_ROW = os.environ.get("TABLEFIND_CAPTION_ROW", "1") != "0"
_YEAR = re.compile(r"^(19|20)\d\d$")


def _row_cells(cells, row):
    d = {}
    for k in row:
        for c, t in cells[k].items():
            d[c] = (d.get(c, "") + " " + t).strip()
    return d


def _join_header(lines, sigs, seps, rows, caption=True, join=True):
    """The rows above the first row of data form the header. There, a row
    whose cells all sit under filled cells of the row above, and hold no
    numbers, is the second line of those labels ("Habitat de" over "fortune"):
    join it to the row above. A group label over several columns keeps its own
    row (the labels under it fill columns it leaves empty). With `caption`, a
    first row that is one long text over most of the table is dropped as a
    caption. Returns rows (lists of line indexes)."""
    if len(rows) < 3 or not seps:
        return rows
    cells = _line_cells(lines, sigs, seps)
    rc = [_row_cells(cells, r) for r in rows]
    num = lambda t: bool(_NUM.match(t)) and not _YEAR.match(t.strip())
    first_data = next((i for i, d in enumerate(rc) if any(c > 0 and num(t) for c, t in d.items())), None)
    if first_data is None or first_data > 5:
        return rows
    out = [rows[0]]
    for i in range(1, first_data if join else 1):
        up, me = _row_cells(cells, out[-1]), rc[i]
        if me and set(me) <= {c for c, t in up.items() if t} and not any(num(t) for t in me.values()):
            out[-1] = out[-1] + rows[i]
        else:
            out.append(rows[i])
    out += rows[first_data if join else 1:]
    if caption and len(out) >= 3:
        d = _row_cells(cells, out[0])
        filled = [t for t in d.values() if t]
        if len(filled) == 1 and len(filled[0]) > 30 and not any(num(t) for t in filled)                 and len(_row_cells(cells, out[1])) >= 2:
            # one line over the table: a caption (the table's own text never runs that long alone
            # above labels for every column); drop its lines
            out = out[1:]
    return out


def finish(pd, box, P, seps, rows, stack_split=None, header_join=None):
    """Grid of (text, colspan, rowspan) rows from column separators and rows of
    line indexes: stacked values split, wrapped header lines joined, cells
    placed, ruled row spans applied."""
    lines, sigs, lh = P["lines"], P["sigs"], P["lh"]
    if STACK_SPLIT if stack_split is None else stack_split:
        rows = _split_stacked(lines, sigs, seps, rows)
    hj = HEADER_JOIN if header_join is None else header_join
    if hj:
        rows = _join_header(lines, sigs, seps, rows, caption=CAPTION_ROW and hj != "join", join=hj != "caption")
    grid = _grid(lines, sigs, seps, rows)
    return _apply_rowspans(grid, _ruled_rowspans(pd, box, lines, rows, seps, lh))


def _tatr_fallback(ctx, pd, box, P, probs, grid):
    from . import tatr, tatr_select as S
    if not tatr.available() or S.models() is None:
        return grid
    cheap = S.cheap_features(probs, len(P["lines"]), grid)
    ws = [w for ln in P["lines"] for w in ln]
    ocr = sum(w.ocr for w in ws) * 2 > len(ws)
    if not (len(ctx) > 2 and ctx[2] == "all") and not S.gate(cheap, ocr):
        return grid
    other = tatr.read(ctx[0], ctx[1], pd, box, P)
    if not other:
        return grid
    p = S.score(S.pair_features(cheap, other, grid), ocr)
    use = p > (S.CHOOSE_OCR_THR if ocr else S.CHOOSE_THR)
    if len(ctx) > 3 and ctx[3] is not None:   # the document's log, for same-layout sharing (tatr_select.share)
        ctx[3].append(dict(ours=grid, tatr=other, p=p, ocr=ocr, key=S.layout_key(grid), use=use))
    return other if use else grid


def structure(pd: PageData, box, method: str = "blend") -> list[list[tuple[str, int, int]]]:
    """Grid of rows; each cell is (text, colspan, rowspan). See read_table."""
    return read_table(pd, box, method)[1]


_NUM = re.compile(r"^[\s$€£(+\-–−]*\d[\d.,\s]*[)%]*$")
STACK_SPLIT = os.environ.get("TABLEFIND_STACK_SPLIT", "1") != "0"


def _line_cells(lines, sigs, seps):
    """Per line: {column: text} (a cell counts in the column where it starts)."""
    out = []
    for k in range(len(lines)):
        d = {}
        for c in sigs[k]:
            col = sum(1 for s in seps if c.x0 + 0.5 > s)
            ws = [w.text for w in lines[k] if c.x0 - 0.1 <= w.x0 and w.x1 <= c.x1 + 0.1]
            d[col] = (d.get(col, "") + " " + " ".join(ws)).strip()
        out.append(d)
    return out


def _split_stacked(lines, sigs, seps, rows):
    """Split a row where two of its lines each hold a short value of their own
    in the same column ("non" over "non", a number over a number): two values
    stacked in one cell are two rows. A value is short if it is a number, or a
    one-word text that is a whole cell of that column at least 3 times in the
    table (yes / no / n.a.). Wrapped text is not split: its lines are not
    values of their own."""
    if not seps or all(len(r) == 1 for r in rows):
        return rows
    cells = _line_cells(lines, sigs, seps)
    from collections import Counter
    seen = Counter((c, t) for d in cells for c, t in d.items())

    def value(c, t):
        return bool(_NUM.match(t)) or (len(t.split()) == 1 and len(t) <= 6 and seen[c, t] >= 3)

    out = []
    for row in rows:
        cur = [row[0]]
        held = {c for c, t in cells[row[0]].items() if c > 0 and value(c, t)}   # columns with a value
        for k in row[1:]:
            b = cells[k]
            mine = {c for c, t in b.items() if c > 0 and value(c, t)}
            if held & mine:
                out.append(cur)
                cur, held = [k], mine
            else:
                cur.append(k)
                held |= mine
        out.append(cur)
    return out


def _grid(lines, sigs, seps, rows):
    """Rows of (start column, text, colspan)."""
    ncols = len(seps) + 1

    def col_of(x):
        return sum(1 for s in seps if x > s)

    grid = []
    for row in rows:
        slots: dict[int, list] = {}
        spans: dict[int, int] = {}
        for k in row:
            for c in sigs[k]:
                a, z = col_of(c.x0 + 0.5), col_of(c.x1 - 0.5)
                ws = [w.text for w in lines[k] if c.x0 - 0.1 <= w.x0 and w.x1 <= c.x1 + 0.1]
                slots.setdefault(a, []).extend(ws)
                spans[a] = max(spans.get(a, 1), z - a + 1)
        out = []
        col = 0
        while col < ncols:
            if col in slots:
                span = min(spans[col], ncols - col)
                # absorb text that landed inside the span
                for cc in range(col + 1, col + span):
                    if cc in slots:
                        slots[col].extend(slots.pop(cc))
                out.append((col, " ".join(slots[col]), span))
                col += span
            else:
                out.append((col, "", 1))
                col += 1
        grid.append(out)
    return grid


def _ruled_rowspans(pd: PageData, box, lines, rows, seps, lh) -> set[tuple[int, int]]:
    """Cells (row, column) that continue the cell above them: in a ruled table,
    the rule between two rows runs under the other columns but not this one."""
    if len(rows) < 2:
        return set()
    x0, t, x1, b = box
    edges = [x0] + list(seps) + [x1]
    cols = list(zip(edges, edges[1:]))
    segs = [s for s in pd.hsegs if t - 3 <= s[1] <= b + 3 and s[2] > x0 and s[0] < x1]
    # only drawn grids: column borders must be drawn too (financial tables
    # underline number columns only, which is not a row span)
    vxs = {round(v[0]) for v in pd.vsegs if x0 + lh < v[0] < x1 - lh and v[1] < b and v[3] > t}
    if not segs or len(vxs) < max(1, 0.5 * len(seps)):
        return set()
    tops = [min(w.top for k in r for w in lines[k]) for r in rows]
    bots = [max(w.bottom for k in r for w in lines[k]) for r in rows]
    out = set()
    for r in range(len(rows) - 1):
        lo, hi = bots[r] - 1, tops[r + 1] + 1
        if hi <= lo:
            continue
        inside = [s for s in segs if lo <= s[1] <= hi]
        if not inside:
            continue
        covered = []
        for a, z in cols:
            covered.append(any(min(s[2], z) - max(s[0], a) > 0.5 * (z - a) for s in inside))
        if sum(covered) >= max(1, 0.5 * len(cols)) and not all(covered):
            out |= {(r + 1, c) for c, cov in enumerate(covered) if not cov}
    return out


def _apply_rowspans(grid, merge) -> list[list[tuple[str, int, int]]]:
    """Fold each cell in `merge` into the cell above it (same start column and
    width), growing that cell's rowspan. Returns (text, colspan, rowspan) rows."""
    cells = [[[c, text, span, 1] for c, text, span in row] for row in grid]
    owner = {}  # (row, start col) -> the cell that now covers it
    for r, row in enumerate(cells):
        for cell in row:
            owner[r, cell[0]] = cell
    dropped = set()
    for r, row in enumerate(cells):
        for cell in row:
            c = cell[0]
            if (r, c) not in merge:
                continue
            above = owner.get((r - 1, c))
            if above is None or above[2] != cell[2]:
                continue
            # a label spans rows; numbers do not (shaded rows can look like
            # partial rules, so be strict)
            if not above[1] or any(ch.isdigit() for ch in above[1] + cell[1]):
                continue
            if cell[1]:
                above[1] = (above[1] + " " + cell[1]).strip()
            above[3] += 1
            owner[r, c] = above
            dropped.add(id(cell))
    return [[(cell[1], cell[2], cell[3]) for cell in row if id(cell) not in dropped] for row in cells]


def to_html(grid) -> str:
    parts = ["<table>"]
    for row in grid:
        parts.append("<tr>")
        for cell in row:
            text, span = cell[0], cell[1]
            rs = cell[2] if len(cell) > 2 else 1
            attr = (f' colspan="{span}"' if span > 1 else "") + (f' rowspan="{rs}"' if rs > 1 else "")
            parts.append(f"<td{attr}>{_html.escape(text)}</td>")
        parts.append("</tr>")
    parts.append("</table>")
    return "".join(parts)


def table_html(pd: PageData, box, method: str = "blend") -> str:
    return to_html(structure(pd, box, method))
