"""Hand-written rows and columns: the rule-based method tablefind used before
its learned models (tablefind/structure_net.py, tablefind/structure_learned.py).
It no longer ships; it is kept as a baseline for train/train_structure.py.

    from structure_rules import read_table_rules
    box, grid = read_table_rules(pd, box)

Columns
  * If the table has vertical rules running most of its height, they are the
    column borders.
  * Otherwise columns come from the whitespace "rhythm": across the table's
    multi-cell lines, mark which x positions are covered by a cell. Vertical
    bands that (almost) no line covers are the gutters between columns. A
    spanning header ("Year ended December 31") covers a gutter in one line
    only, so it does not hide that gutter.
Rows
  * If the table has horizontal rules between most rows, the lines between two
    rules form one row, so wrapped cell text stays in one cell.
  * Otherwise every text line is a row, except that
    - a label which wraps onto the next line (only the first column filled, no
      closing ":") is joined to the line below it, and
    - a line that only carries on the text above (empty first column, no
      numbers, only columns the row above uses) is joined to that row.
  * Rows never cross a horizontal rule; a few lines of plain text above the
    first rule (a header that wraps) are one row.
Cells
  * Each line is split into cells at wide gaps (same splitter as align.py);
    a cell covering several column bands becomes a colspan.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tablefind.structure import finish  # noqa: E402


def _merge_close(xs, tol):
    out = []
    for x in sorted(xs):
        if out and x - out[-1] <= tol:
            out[-1] = (out[-1] + x) / 2
        else:
            out.append(x)
    return out


def _column_separators(sigs, box, lh, vrules):
    x0, _, x1, _ = box
    inner_v = [v for v in vrules if x0 + lh < v < x1 - lh]
    if len(inner_v) >= 1:
        return _merge_close(inner_v, lh / 2), "rules"
    multi = [cells for cells in sigs if len(cells) >= 2]
    if not multi:
        return [], "none"
    step = 0.5
    n = int((x1 - x0) / step) + 2
    cover = [0] * n
    for cells in multi:
        for c in cells:
            a = max(0, int((c.x0 - x0) / step))
            z = min(n, int((c.x1 - x0) / step) + 1)
            for i in range(a, z):
                cover[i] += 1
    # spanning headers and stray notes may cross a gutter in a line or two
    allowed = max(1 if len(multi) >= 4 else 0, int(0.1 * len(multi)))
    seps = []
    i = 0
    min_w = max(2.0, 0.4 * lh) / step
    while i < n:
        if cover[i] <= allowed:
            j = i
            while j < n and cover[j] <= allowed:
                j += 1
            # ignore the empty margin before the first / after the last cell
            if i > 0 and j < n and (j - i) >= min_w:
                seps.append(x0 + (i + j) / 2 * step)
            i = j
        else:
            i += 1
    return seps, "whitespace"


def _is_continuation(cells, prev_cells, first_sep, gap, lh):
    """A line that only carries on the text of the row above: nothing in the
    first column, no numbers, and only columns the row above already uses."""
    if not cells or gap > 0.6 * lh:
        return False
    if cells[0].x0 < first_sep or any(c.numeric for c in cells):
        return False
    used = [(c.x0, c.x1) for c in prev_cells]
    return all(any(min(c.x1, b) - max(c.x0, a) > 0 for a, b in used) for c in cells)


def _text_rows(idx, sigs, tops, bots, lh, ncols, seps, lines):
    rows = []
    first_sep = seps[0] if seps else 1e9
    k = 0
    while k < len(idx):
        cur = [idx[k]]
        i = idx[k]
        # join a wrapped first-column label onto the next line
        if k + 1 < len(idx):
            j = idx[k + 1]
            cells = sigs[i]
            only_first = all(c.x1 <= first_sep + 2 for c in cells)
            text = " ".join(w.text for w in lines[i]).strip()
            nxt_first = sigs[j] and sigs[j][0].x0 >= min(c.x0 for c in cells) - 1
            close = tops[j] - bots[i] < 0.5 * lh
            if only_first and ncols > 1 and not text.endswith(":") and nxt_first and close \
                    and len(sigs[j]) >= 2:
                k += 1
                cur.append(j)
        # then any lines that only continue its text
        while k + 1 < len(idx) and _is_continuation(
                sigs[idx[k + 1]], [c for q in cur for c in sigs[q]], first_sep,
                tops[idx[k + 1]] - bots[idx[k]], lh):
            k += 1
            cur.append(idx[k])
        rows.append(cur)
        k += 1
    return rows


def _rows(lines, sigs, hrules, lh, ncols, seps):
    """List of rows, each a list of line indexes."""
    if not lines:
        return []
    tops = [min(w.top for w in ln) for ln in lines]
    bots = [max(w.bottom for w in ln) for ln in lines]
    inner_h = _merge_close([h for h in hrules if tops[0] + 0.3 * lh < h < bots[-1] - 0.3 * lh], lh / 2)
    bands = [list(range(len(lines)))]
    if inner_h:
        bounds = [-1e9] + inner_h + [1e9]
        bands = [[k for k in range(len(lines)) if lo <= (tops[k] + bots[k]) / 2 < hi]
                 for lo, hi in zip(bounds, bounds[1:])]
        bands = [b for b in bands if b]
    # ruled rows: rules between most rows, so the lines between two rules are one row
    ruled = len(inner_h) >= 2 and len(bands) >= 0.25 * len(lines)
    full_grid = len(inner_h) >= max(2, 0.5 * (len(lines) - 1))

    def stacked_numbers(b):
        # numbers stacked in two or more columns of a band: those lines are
        # separate rows that happen to share a ruled band
        from collections import Counter
        cnt = Counter(col_of_x(c.xc) for k in b for c in sigs[k] if c.numeric)
        return sum(1 for v in cnt.values() if v >= 2) >= 2

    def col_of_x(x):
        return sum(1 for s in seps if x > s)

    rows = []
    for bi, b in enumerate(bands):
        header_band = (bi == 0 and len(bands) > 1 and 2 <= len(b) <= 6
                       and not any(c.numeric for k in b for c in sigs[k]))
        if header_band or full_grid or (ruled and len(b) <= 6 and not stacked_numbers(b)):
            rows.append(b)
        else:
            rows += _text_rows(b, sigs, tops, bots, lh, ncols, seps, lines)
    return rows



def read_table_rules(pd, box):
    """(box, grid) like tablefind.structure.read_table, with the rules above
    choosing the column gaps and row breaks."""
    from tablefind import structure_learned as L
    P = L.prep(pd, box)
    if P is None:
        return tuple(box), []
    lines, sigs, lh = P["lines"], P["sigs"], P["lh"]
    seps, _ = _column_separators(sigs, box, lh, P["vr"])
    rows = _rows(lines, sigs, P["hr"], lh, len(seps) + 1, seps)
    grid = finish(pd, box, P, seps, rows)
    x0, t, x1, b = box
    if P["trimmed"][0]:
        t = max(t, min(w.top for w in lines[0]) - 1.0)
    if P["trimmed"][1]:
        b = min(b, max(w.bottom for w in lines[-1]) + 1.0)
    return (x0, t, x1, b), grid
