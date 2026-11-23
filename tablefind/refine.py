"""Fix two common mistakes in a found table box, using only the PDF's words.

1. Two tables stacked in one box, with the second table's caption
   ("Table 7.5 ...") between them: split the box at the caption.
2. A table set beside a column of body text (two-column pages): the box
   spans both. Trim the box to the side that is not running prose.

Both run after the boxes are chosen and before rows and columns are read.
They return the box unchanged when they are not sure.
"""

from __future__ import annotations

import re
from statistics import median

import numpy as np

from .layout import text_lines
from .loader import PageData, Word

CAPTION_RE = re.compile(r"^\s*(table|tab\.|tbl\.|tableau)\s*[0-9IVX]+[.:\s-]", re.IGNORECASE)
NUM_RE = re.compile(r"^[\$€£(]*[-–+]?[\d.,]+%?\)?$")
PAD = 1.0


def _words_in(pd: PageData, box) -> list[Word]:
    x0, t, x1, b = box
    return [w for w in pd.words
            if x0 - 1 <= (w.x0 + w.x1) / 2 <= x1 + 1 and t - 1 <= (w.top + w.bottom) / 2 <= b + 1]


def _extent(words, box):
    """Box shrunk to its words, never grown."""
    x0, t, x1, b = box
    return (max(x0, min(w.x0 for w in words) - PAD), max(t, min(w.top for w in words) - PAD),
            min(x1, max(w.x1 for w in words) + PAD), min(b, max(w.bottom for w in words) + PAD))


def split_at_captions(pd: PageData, box) -> list[tuple]:
    """Split where a "Table N" caption line sits inside the box, with at
    least two lines of table on each side."""
    words = _words_in(pd, box)
    lines = text_lines(words)
    if len(lines) < 6:
        return [tuple(box)]
    cuts = [k for k in range(2, len(lines) - 2)
            if CAPTION_RE.match(" ".join(w.text for w in lines[k]))]
    if not cuts:
        return [tuple(box)]
    out, start = [], 0
    for k in cuts + [len(lines)]:
        part = [w for ln in lines[start:k] for w in ln]
        if part and k - start >= 2:
            out.append(_extent(part, box))
        start = k + 1
    return out if len(out) >= 2 else [tuple(box)]


def _prose_side(segs, width) -> bool:
    """segs: per text line, the words on one side of a gutter. Running text:
    most lines carry many words and fill the side's width."""
    segs = [s for s in segs if s]
    if len(segs) < 4:
        return False
    full = 0
    for s in segs:
        span = max(w.x1 for w in s) - min(w.x0 for w in s)
        if len(s) >= 5 and span >= 0.8 * width:
            full += 1
    nums = sum(bool(NUM_RE.match(w.text)) for s in segs for w in s)
    nw = sum(len(s) for s in segs)
    return full >= 0.6 * len(segs) and nums <= 0.1 * nw


def _side_stats(segs):
    """What the trimmed-off side looks like: lines, share of lines that start
    in lower case (running text), words per line, share of words ending in
    . , or ;"""
    segs = [s for s in segs if s]
    nw = max(1, sum(len(s) for s in segs))
    return [float(len(segs)),
            sum(s[0].text[:1].islower() for s in segs) / max(1, len(segs)),
            nw / max(1, len(segs)),
            sum(w.text[-1:] in ".,;" for s in segs for w in s) / nw]


def trim_beside_prose(pd: PageData, box):
    """If an empty vertical gutter splits the box into running prose on one
    side and a table on the other, keep the table side. Returns
    (box, stats of the side that was cut off, or None)."""
    words = _words_in(pd, box)
    if len(words) < 12:
        return tuple(box), None
    x0, t, x1, b = box
    lines = text_lines(words)
    lh = median(w.bottom - w.top for w in words) or 10.0
    step = 0.5
    n = int((x1 - x0) / step) + 2
    cov = np.zeros(n)
    for w in words:
        a = int(max(0, (w.x0 - x0) / step))
        z = int(min(n, (w.x1 - x0) / step + 1))
        cov[a:z] += 1
    free = cov == 0
    best, stats = tuple(box), None
    on = np.concatenate([[False], free, [False]])
    d = np.diff(on.astype(np.int8))
    for i, j in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        g0, g1 = x0 + i * step, x0 + j * step
        if (g1 - g0) < 0.8 * lh or g0 - x0 < 0.2 * (x1 - x0) or x1 - g1 < 0.2 * (x1 - x0):
            continue
        left = [[w for w in ln if w.x1 <= g0] for ln in lines]
        right = [[w for w in ln if w.x0 >= g1] for ln in lines]
        lp, rp = _prose_side(left, g0 - x0), _prose_side(right, x1 - g1)
        if lp == rp:
            continue
        keep = right if lp else left
        kw = [w for s in keep for w in s]
        multi = sum(1 for s in keep if len(s) >= 2)
        if multi >= 2 and len(kw) >= 4:
            best, stats = _extent(kw, box), _side_stats(right if not lp else left)
            break
    return best, stats


REFINE_FEATURES = ["ref_variant", "ref_split", "ref_trim", "ref_area_ratio",
                   "ref_cut_lines", "ref_cut_lower", "ref_cut_wpl", "ref_cut_punct"]
NO_REFINE = [0.0] * len(REFINE_FEATURES)


def variants(pd: PageData, box) -> list[tuple[tuple, list[float]]]:
    """Other readings of a candidate box: split at inner captions and/or
    trimmed beside body text, each with its REFINE_FEATURES row. Empty when
    nothing applies. The rescorer chooses between a box and its variants."""
    parts = split_at_captions(pd, box)
    split = len(parts) > 1
    out = []
    a0 = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    for part in parts:
        nb, st = trim_beside_prose(pd, part)
        if not split and st is None:
            continue
        ar = (nb[2] - nb[0]) * (nb[3] - nb[1]) / a0
        out.append((tuple(nb), [1.0, float(split), float(st is not None), ar] + (st or [0.0] * 4)))
        if split and st is not None:  # the split part untrimmed, too
            ar = (part[2] - part[0]) * (part[3] - part[1]) / a0
            out.append((tuple(part), [1.0, 1.0, 0.0, ar, 0.0, 0.0, 0.0, 0.0]))
    return out
