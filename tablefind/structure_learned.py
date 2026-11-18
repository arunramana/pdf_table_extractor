"""Learned rows and columns: two small LightGBM models decide

* which whitespace gaps inside a table are column borders (gutters), and
* which pairs of neighbouring text lines start a new row (the rest are text
  that wraps inside a cell).

Both read only simple layout facts (gap sizes, alignment, numbers, rules), so
they run in well under a millisecond per table. They were trained on FinTabNet
training pages kept apart from the benchmark (train/train_structure.py).
"""

from __future__ import annotations

import re
from pathlib import Path
from statistics import median

from .align import _clean_line, signatures
from .layout import text_lines

COLS_MODEL = Path(__file__).with_name("structure_cols_lgbm.txt")
ROWS_MODEL = Path(__file__).with_name("structure_rows_lgbm.txt")
_MODELS = None


def prep(pd, box):
    """Words, lines, cells and rules of one table box."""
    from .structure import _drop_spaced_leaders, _rules_in, _words_in
    words = _words_in(pd, box)
    if not words:
        return None
    lh = median(w.bottom - w.top for w in words) or 10.0
    lines = [ln for ln in (_clean_line(_drop_spaced_leaders(ln)) for ln in text_lines(words)) if ln]
    if not lines:
        return None
    sigs = signatures(lines, lh)
    vr, hr = _rules_in(pd, box, lh)
    return dict(words=words, lh=lh, lines=lines, sigs=sigs, vr=vr, hr=hr, box=box)


ROW_FEATS = ['gap_lh', 'gap_rel_med', 'gap_rel_prev', 'gap_rel_next', 'rule_between', 'rule_w',
             'a_ncells', 'b_ncells', 'a_first', 'b_first', 'a_num', 'b_num', 'a_colon', 'a_end_cont',
             'b_lower', 'b_upper', 'indent_diff', 'b_indent', 'a_width', 'b_width', 'b_subset_a',
             'a_only_first', 'b_only_first', 'pos', 'n_lines', 'h_diff', 'a_ncols', 'b_ncols',
             'ruled_table', 'vrules', 'a_num_any', 'b_num_any', 'b_starts_num', 'a_last_num']
COL_FEATS = ['width_lh', 'cover_multi', 'cover_all', 'n_multi', 'left_edge_al', 'right_edge_al',
             'num_left', 'num_right', 'vrule', 'pos', 'rel_pos', 'thr_level', 'gap_rank',
             'n_cand', 'cross_lines', 'left_fill', 'right_fill', 'width_rel_med']
NUMRE = re.compile(r'^[\$€£(]*[-–+]?[\d.,]+%?\)?$')


def gutter_cands(P):
    """Candidate column gaps: (x0, x1, feats)."""
    sigs, box, lh = P['sigs'], P['box'], P['lh']
    x0, _, x1, _ = box
    step = 0.5
    n = int((x1 - x0) / step) + 2
    multi = [c for c in sigs if len(c) >= 2]
    nm = max(1, len(multi))
    cov_m = [0] * n; cov_a = [0] * n
    for cells in sigs:
        for c in cells:
            a = max(0, int((c.x0 - x0) / step)); z = min(n, int((c.x1 - x0) / step) + 1)
            for i in range(a, z):
                cov_a[i] += 1
                if len(cells) >= 2:
                    cov_m[i] += 1
    out = {}
    levels = [0, 1, 2, max(3, int(0.1 * nm)), int(0.2 * nm), int(0.35 * nm)]
    for li, t in enumerate(levels):
        i = 0
        while i < n:
            if cov_m[i] <= t:
                j = i
                while j < n and cov_m[j] <= t:
                    j += 1
                if i > 0 and j < n and (j - i) * step >= 1.0:
                    key = (i, j)
                    if key not in out:
                        out[key] = li
                i = j
            else:
                i += 1
    cands = []
    widths = [(j - i) * step for (i, j) in out]
    medw = median(widths) if widths else 1
    allcells = [c for cells in sigs for c in cells]
    order = sorted(out, key=lambda k: -(k[1] - k[0]))
    rank = {k: r for r, k in enumerate(order)}
    for (i, j), li in out.items():
        gx0, gx1 = x0 + i * step, x0 + j * step
        cm = max(cov_m[i:j]); ca = max(cov_a[i:j])
        left = [c for c in allcells if gx0 - 3 * lh < c.x1 <= gx0 + 0.6]
        right = [c for c in allcells if gx1 - 0.6 <= c.x0 < gx1 + 3 * lh]
        lal = sum(1 for c in left if abs(c.x1 - gx0) < 1.5) / max(1, len(sigs))
        ral = sum(1 for c in right if abs(c.x0 - gx1) < 1.5) / max(1, len(sigs))
        vr = any(gx0 - 1 <= v <= gx1 + 1 for v in P['vr'])
        lf = sum(1 for cells in sigs if any(gx0 - 6 * lh < c.x1 <= gx0 + 0.6 for c in cells)) / len(sigs)
        rf = sum(1 for cells in sigs if any(gx1 - 0.6 <= c.x0 < gx1 + 6 * lh for c in cells)) / len(sigs)
        f = [(gx1 - gx0) / lh, cm / nm, ca / len(sigs), len(multi), lal, ral,
             sum(c.numeric for c in left) / max(1, len(left)), sum(c.numeric for c in right) / max(1, len(right)),
             float(vr), (gx0 - x0) / max(1, x1 - x0), ((gx0 + gx1) / 2 - x0) / max(1, x1 - x0), li, rank[(i, j)],
             len(out), ca, lf, rf, (gx1 - gx0) / max(0.5, medw)]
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


def layout(P, thr_cols=0.5, thr_rows=0.5):
    """Column separators and rows (lists of line indexes) for a prepared table."""
    import numpy as np
    cm, rm = models()
    cands = gutter_cands(P)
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
