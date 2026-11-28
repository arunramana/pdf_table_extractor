"""Learned rows and columns: two small LightGBM models decide

* which whitespace gaps inside a table are column borders (gutters), and
* which pairs of neighbouring text lines start a new row (the rest are text
  that wraps inside a cell).

Both read only simple layout facts (gap sizes, alignment, numbers, rules), so
they run in well under a millisecond per table. They were trained on FinTabNet
training pages kept apart from the benchmark (train/train_structure.py).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from statistics import median

from .align import _clean_line, signatures
from .layout import text_lines
from .loader import Word

COLS_MODEL = Path(__file__).with_name("structure_cols_lgbm.txt")
ROWS_MODEL = Path(__file__).with_name("structure_rows_lgbm.txt")
_MODELS = None
# A word space is at most this many line heights (chosen on the dev pages,
# results/icdar_gap_2026-11-23.md). Without a cap, a tightly set table has no
# ordinary spaces to measure and whole rows read as one cell.
SP_MAX = 0.25


# OCR words are as tall as their line's ink, so a line without descenders
# (or ascenders) is shorter than one with them, and the gap between a cell's
# wrapped lines looks like a row break (results/ocr_noise_2026-11-23.md).
# For rows and columns, OCR words get the text layer's boxes instead: one
# font size tall, ending 0.2 font sizes below the baseline (loader.py). The
# font size comes from the table's median ink height above the baseline,
# which is ASC of the font size (0.716 measured on clean renders of the dev
# pages; the baseline itself matched the text layer's to 1%).
FONT_BOXES = os.environ.get("TABLEFIND_FONT_BOXES", "1") != "0"
ASC = 0.72


def _font_boxes(lines):
    """Lines with their OCR words re-boxed one font size tall on the line's
    median baseline (a scan's leftover tilt, or one misread word, then does
    not make a line taller). Lines are grouped first, from the ink boxes, so
    this never joins lines. Text-layer words are left alone."""
    asc = [w.asc for ln in lines for w in ln if w.base is not None and w.asc > 0]
    if not asc:
        return lines
    size = median(asc) / ASC
    out = []
    for ln in lines:
        bl = [w.base for w in ln if w.base is not None]
        mid = median(bl) if bl else None
        row = []
        for w in ln:
            if w.base is not None:
                bot = mid + 0.2 * size
                w = Word(w.x0, bot - size, w.x1, bot, w.text, True, w.base, w.asc, conf=w.conf)
            row.append(w)
        out.append(row)
    return out


BULLETS = os.environ.get("TABLEFIND_BULLETS", "1") != "0"
BULLET_CHARS = set("•▪◦‣∙")


def _join_bullets(ln, lh):
    """A list bullet ("•") and the word after it as one word, so the bullets
    do not make a column of their own."""
    out, k = [], 0
    while k < len(ln):
        w = ln[k]
        if (w.text in BULLET_CHARS and k + 1 < len(ln) and ln[k + 1].x0 - w.x1 < 3 * lh
                and ln[k + 1].text not in BULLET_CHARS):
            n = ln[k + 1]
            out.append(Word(w.x0, min(w.top, n.top), n.x1, max(w.bottom, n.bottom),
                            w.text + " " + n.text, n.ocr, n.base, n.asc, n.turn, n.conf))
            k += 2
        else:
            out.append(w)
            k += 1
    return out


def prep(pd, box):
    """Words, lines, cells and rules of one table box."""
    from .structure import _drop_spaced_leaders, _rules_in, _words_in
    words = _words_in(pd, box)
    if not words:
        return None
    lines = text_lines(words)
    if FONT_BOXES:
        lines = _font_boxes(lines)
        words = [w for ln in lines for w in ln]
    lh = median(w.bottom - w.top for w in words) or 10.0
    lines = [ln for ln in (_clean_line(_drop_spaced_leaders(ln)) for ln in lines) if ln]
    if BULLETS:
        lines = [_join_bullets(ln, lh) for ln in lines]
    if not lines:
        return None
    sigs = signatures(lines, lh, sp_max=SP_MAX * lh)
    n = len(lines)
    lines, sigs, cut_top = _trim(lines, sigs)
    if not lines:
        return None
    vr, hr = _rules_in(pd, box, lh)
    return dict(words=words, lh=lh, lines=lines, sigs=sigs, vr=vr, hr=hr, box=box,
                trimmed=(cut_top > 0, cut_top + len(lines) < n))


CAPTION_RE = re.compile(r"^(table|tab\.|figure|fig\.|exhibit|chart)\s*[\dIVX]", re.I)
# "Table 4:", "Table A-1.", "Figure 3.2 -": a caption even when its words are spread
# into several cells
CAPTION_STRONG_RE = re.compile(
    r"^(table|tab\.|figure|fig\.|exhibit|chart)\s*[A-Z]?[-.]?\s?[\dIVX]+(\.\d+)*[a-z]?\s*[.:\-–]\s", re.I)
CAPTION_GAP = float(os.environ.get("TABLEFIND_CAPTION_GAP", "0.5"))  # line heights
NOTE_RE = re.compile(r"^(sources?|notes?|n\.b\.|\*+|[†‡§¹²³⁴⁵]|\(?[a-z0-9]\)|[a-z0-9]\))\s*[:.]?\s", re.I)


def _prose(text: str) -> bool:
    """A sentence rather than a cell: several words ending like a sentence."""
    return len(text.split()) >= 6 and text.rstrip()[-1:] in ".:;"


def _height(ln):
    return median(w.bottom - w.top for w in ln)


def _gap(a, b):
    """Space between two lines (top of b less bottom of a)."""
    return median(w.top for w in b) - median(w.bottom for w in a)


def _trim(lines, sigs):
    """Drop a caption or a sentence of body text caught at the top of the box,
    and footnotes or sources at the bottom: one-cell lines that do not belong
    to the grid."""
    def text(k):
        return " ".join(w.text for w in lines[k])
    a, z = 0, len(lines)
    while z - a > 2 and ((len(sigs[a]) == 1 and (CAPTION_RE.match(text(a)) or _prose(text(a))))
                         or (CAPTION_STRONG_RE.match(text(a)) and CAPTION_GAP > 0)):
        cap = CAPTION_RE.match(text(a)) or CAPTION_STRONG_RE.match(text(a))
        a += 1
        # a caption's second line, set tight under it
        while (cap and z - a > 2 and len(sigs[a]) == 1 and not CAPTION_RE.match(text(a))
               and _gap(lines[a - 1], lines[a]) < CAPTION_GAP * _height(lines[a - 1])):
            a += 1
    while z - a > 2 and len(sigs[z - 1]) == 1 and (NOTE_RE.match(text(z - 1)) or _prose(text(z - 1))):
        z -= 1
    return lines[a:z], sigs[a:z], a


ROW_FEATS = ['gap_lh', 'gap_rel_med', 'gap_rel_prev', 'gap_rel_next', 'rule_between', 'rule_w',
             'a_ncells', 'b_ncells', 'a_first', 'b_first', 'a_num', 'b_num', 'a_colon', 'a_end_cont',
             'b_lower', 'b_upper', 'indent_diff', 'b_indent', 'a_width', 'b_width', 'b_subset_a',
             'a_only_first', 'b_only_first', 'pos', 'n_lines', 'h_diff', 'a_ncols', 'b_ncols',
             'ruled_table', 'vrules', 'a_num_any', 'b_num_any', 'b_starts_num', 'a_last_num']
COL_FEATS = ['width_lh', 'cover_multi', 'cover_all', 'n_multi', 'left_edge_al', 'right_edge_al',
             'num_left', 'num_right', 'vrule', 'pos', 'rel_pos', 'thr_level', 'gap_rank',
             'n_cand', 'cross_lines', 'left_fill', 'right_fill', 'width_rel_med']
NUMRE = re.compile(r'^[\$€£(]*[-–+]?[\d.,]+%?\)?$')


def _runs(mask):
    """(start, end) of each run of True in a 1-d bool array."""
    import numpy as np
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist())


def gutter_cands(P):
    """Candidate column gaps: (x0, x1, feats). Gaps are the runs of x where few
    multi-cell lines have text, taken at several tolerance levels."""
    import numpy as np
    sigs, box, lh = P['sigs'], P['box'], P['lh']
    x0, _, x1, _ = box
    step = 0.5
    n = int((x1 - x0) / step) + 2
    multi = [c for c in sigs if len(c) >= 2]
    nm = max(1, len(multi))
    nl = len(sigs)
    cells = [c for cs in sigs for c in cs]
    li_of = np.array([k for k, cs in enumerate(sigs) for _ in cs])
    cx0 = np.array([c.x0 for c in cells]); cx1 = np.array([c.x1 for c in cells])
    num = np.array([c.numeric for c in cells], dtype=float)
    is_m = np.array([len(sigs[k]) >= 2 for k in li_of])
    a = np.clip(((cx0 - x0) / step).astype(int), 0, n)
    z = np.clip(((cx1 - x0) / step).astype(int) + 1, 0, n)
    da = np.zeros(n + 1); np.add.at(da, a, 1); np.add.at(da, z, -1)
    dm = np.zeros(n + 1); np.add.at(dm, a[is_m], 1); np.add.at(dm, z[is_m], -1)
    cov_a = np.cumsum(da)[:n]; cov_m = np.cumsum(dm)[:n]
    out = {}
    levels = [0, 1, 2, max(3, int(0.1 * nm)), int(0.2 * nm), int(0.35 * nm)]
    for li, t in enumerate(levels):
        for i, j in _runs(cov_m <= t):
            if i > 0 and j < n and (j - i) * step >= 1.0 and (i, j) not in out:
                out[i, j] = li
    if not out:
        return []
    widths = [(j - i) * step for (i, j) in out]
    medw = median(widths)
    order = sorted(out, key=lambda k: -(k[1] - k[0]))
    rank = {k: r for r, k in enumerate(order)}
    vr = np.array(P['vr']) if P['vr'] else None
    cands = []
    for (i, j), li in out.items():
        gx0, gx1 = x0 + i * step, x0 + j * step
        cm = cov_m[i:j].max(); ca = cov_a[i:j].max()
        lm = (cx1 > gx0 - 3 * lh) & (cx1 <= gx0 + 0.6)
        rmask = (cx0 >= gx1 - 0.6) & (cx0 < gx1 + 3 * lh)
        nlft, nrgt = int(lm.sum()), int(rmask.sum())
        lal = int((lm & (np.abs(cx1 - gx0) < 1.5)).sum()) / max(1, nl)
        ral = int((rmask & (np.abs(cx0 - gx1) < 1.5)).sum()) / max(1, nl)
        hasv = bool(vr is not None and ((vr >= gx0 - 1) & (vr <= gx1 + 1)).any())
        lf = len(np.unique(li_of[(cx1 > gx0 - 6 * lh) & (cx1 <= gx0 + 0.6)])) / nl
        rf = len(np.unique(li_of[(cx0 >= gx1 - 0.6) & (cx0 < gx1 + 6 * lh)])) / nl
        f = [(gx1 - gx0) / lh, cm / nm, ca / nl, len(multi), lal, ral,
             float(num[lm].sum()) / max(1, nlft), float(num[rmask].sum()) / max(1, nrgt),
             float(hasv), (gx0 - x0) / max(1, x1 - x0), ((gx0 + gx1) / 2 - x0) / max(1, x1 - x0), li, rank[i, j],
             len(out), float(ca), lf, rf, (gx1 - gx0) / max(0.5, medw)]
        cands.append((gx0, gx1, f))
    return cands


def row_pairs(P, seps):
    lines, sigs, lh, box = P['lines'], P['sigs'], P['lh'], P['box']
    tops = [min(w.top for w in l) for l in lines]; bots = [max(w.bottom for w in l) for l in lines]
    hs = [median(w.bottom - w.top for w in l) for l in lines]
    gaps = [tops[k + 1] - bots[k] for k in range(len(lines) - 1)]
    mg = median(gaps) if gaps else 1.0
    first = seps[0] if seps else 1e9
    W = max(1.0, box[2] - box[0])
    col = lambda x: sum(1 for s in seps if x > s)
    hr = [h for h in P['hr']]
    ruled = len(hr) >= 3
    out = []
    for k in range(len(lines) - 1):
        a, b = sigs[k], sigs[k + 1]
        ta = ' '.join(w.text for w in lines[k]); tb = ' '.join(w.text for w in lines[k + 1])
        rb = [h for h in hr if bots[k] - 1 <= h <= tops[k + 1] + 1]
        ca = {col(c.xc) for c in a}; cb = {col(c.xc) for c in b}
        g = gaps[k]
        f = [g / lh, g / max(0.1, mg), g / max(0.1, gaps[k - 1]) if k > 0 else 1.0,
             g / max(0.1, gaps[k + 1]) if k + 1 < len(gaps) else 1.0,
             float(bool(rb)), 0.0 if not rb else 1.0, len(a), len(b),
             float(a[0].x0 < first), float(b[0].x0 < first),
             sum(c.numeric for c in a) / len(a), sum(c.numeric for c in b) / len(b),
             float(ta.rstrip().endswith(':')), float(bool(re.search(r'[,\-–(]$|\b(and|of|the|for|in|to)$', ta.strip()))),
             float(tb[:1].islower()), float(tb[:1].isupper()),
             (b[0].x0 - a[0].x0) / lh, (b[0].x0 - box[0]) / lh,
             (a[-1].x1 - a[0].x0) / W, (b[-1].x1 - b[0].x0) / W, float(cb <= ca),
             float(all(c.x1 <= first + 2 for c in a)), float(all(c.x1 <= first + 2 for c in b)),
             k / len(lines), len(lines), (hs[k + 1] - hs[k]) / lh, len(ca), len(cb),
             float(ruled), float(len(P['vr']) > 0), float(any(c.numeric for c in a)), float(any(c.numeric for c in b)),
             float(b[0].numeric), float(a[-1].numeric)]
        out.append(f)
    return out


def models():
    """(columns model, rows model), or None if LightGBM or the files are missing."""
    global _MODELS
    if _MODELS is None:
        try:
            import lightgbm as lgb
            _MODELS = (lgb.Booster(model_file=str(COLS_MODEL)), lgb.Booster(model_file=str(ROWS_MODEL)))
        except Exception:  # noqa: BLE001 - fall back to the rule-based layout
            _MODELS = False
    return _MODELS or None


def pick_gutters(cands, p, thr=0.5):
    """Best-first: keep a gap if the model likes it and it does not overlap a kept one."""
    kept = []
    for k in sorted(range(len(cands)), key=lambda i: -p[i]):
        if p[k] < thr:
            break
        a, b = cands[k][0], cands[k][1]
        if all(b <= x0 or a >= x1 for x0, x1 in kept):
            kept.append((a, b))
    return sorted((a + b) / 2 for a, b in kept)


def layout(P, thr_cols=0.5, thr_rows=0.5, seps=None):
    """Column separators and rows (lists of line indexes) for a prepared table."""
    import numpy as np
    cm, rm = models()
    cands = gutter_cands(P) if seps is None else None
    if seps is None:
        seps = pick_gutters(cands, cm.predict(np.array([c[2] for c in cands]), num_threads=1), thr_cols) if cands else []
    rows = [[0]]
    if len(P["lines"]) > 1:
        pr = rm.predict(np.array(row_pairs(P, seps)), num_threads=1)
        for k, q in enumerate(pr):
            if q >= thr_rows:
                rows.append([k + 1])
            else:
                rows[-1].append(k + 1)
    return seps, rows
