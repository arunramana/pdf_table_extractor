"""When to use the Table Transformer's rows and columns instead of our own.

Two small LightGBM models (train/train_tatr_select.py):
  * gate: from our own reading only (how sure the row and column models were,
    and the grid's shape), predicts how much the Table Transformer would gain.
    Only when it says it might do we run the slow model at all.
  * chooser: adds the Table Transformer's grid and how well the two readings
    agree, and gives the probability that its grid scores better (a classifier,
    each table weighted by how much the choice matters); used when > 0.5.
The gate predicts the gain in GriTS-Con on answer-key tables.
"""

from __future__ import annotations

import html as _html
import re
from pathlib import Path

import numpy as np

GATE_MODEL = Path(__file__).with_name("tatr_gate_lgbm.txt")
CHOOSE_MODEL = Path(__file__).with_name("tatr_choose_lgbm.txt")
GATE_THR = 0.0
CHOOSE_THR = 0.5   # the chooser is a classifier: P(TATR grid scores better)
# Tables read with OCR keep the earlier pair (a regression on the gain, used when > 0):
# the classifier picked the Table Transformer too often on poor scans
# (results/better_chooser_2026-11-29.md).
GATE_OCR_MODEL = Path(__file__).with_name("tatr_gate_ocr_lgbm.txt")
CHOOSE_OCR_MODEL = Path(__file__).with_name("tatr_choose_ocr_lgbm.txt")
CHOOSE_OCR_THR = 0.0
NUM = re.compile(r"^[\s$€£(+\-–−]*[\d.,]+[)%]*$")
_M = None


def parse_html(h: str):
    """(text, colspan, rowspan) rows of a simple HTML table."""
    if not h:
        return []
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", h, flags=re.S):
        row = []
        for m in re.finditer(r"<(td|th)([^>]*)>(.*?)</\1>", tr, flags=re.S):
            a = m.group(2)
            cs = re.search(r'colspan="?(\d+)', a)
            rs = re.search(r'rowspan="?(\d+)', a)
            row.append((_html.unescape(re.sub(r"<[^>]+>", "", m.group(3))).strip(),
                        int(cs[1]) if cs else 1, int(rs[1]) if rs else 1))
        rows.append(row)
    return rows


def shape(grid):
    """rows, columns, spanning cells, empty share, numeric share, mean words per cell."""
    if not grid:
        return [0, 0, 0, 0, 0, 0]
    cells = [c for r in grid for c in r]
    nc = max(sum(c[1] for c in r) for r in grid)
    spans = sum(1 for c in cells if c[1] > 1 or c[2] > 1)
    empty = sum(1 for c in cells if not c[0]) / len(cells)
    full = [c for c in cells if c[0]]
    num = sum(1 for c in full if NUM.match(c[0])) / max(1, len(full))
    words = np.mean([len(c[0].split()) for c in full]) if full else 0
    return [len(grid), nc, spans, empty, num, float(words)]


def cheap_features(probs, nlines: int, ours):
    """From our own reading: `probs` from structure_net.layout_blend(probs=...),
    `ours` our grid (or its HTML)."""
    g = parse_html(ours) if isinstance(ours, str) else ours
    pr = (probs or {}).get("rows", []) or []
    pc = (probs or {}).get("cols", []) or []
    f = []
    for ps in (pr, pc):
        a = 1 - 2 * np.abs(np.array(ps, float) - 0.5) if ps else np.zeros(1)
        f += [float(a.max()), float(a.mean()), float((a > 0.5).sum()), float((a > 0.5).mean()), len(ps)]
    return f + [nlines] + shape(g)


def _texts(grid):
    from collections import Counter
    return Counter(re.sub(r"\s+", "", c[0]) for r in grid for c in r if c[0])


def agreement(ours, theirs):
    """Share of our non-empty cells whose text is also a cell of theirs, and the reverse."""
    a, b = _texts(ours), _texts(theirs)
    inter = sum((a & b).values())
    return [inter / max(1, sum(a.values())), inter / max(1, sum(b.values()))]


def pair_features(cheap, theirs, ours=None):
    """cheap features + the Table Transformer grid's shape + agreement (ours: our grid or HTML)."""
    t = parse_html(theirs) if isinstance(theirs, str) else (theirs or [])
    o = parse_html(ours) if isinstance(ours, str) else (ours or [])
    st = shape(t)
    so = cheap[-6:]
    return list(cheap) + st + [st[0] - so[0], st[1] - so[1]] + agreement(o, t)


def models():
    """{"pdf": (gate, chooser), "ocr": (gate, chooser)}, or None if LightGBM or a file is missing."""
    global _M
    if _M is None:
        try:
            import lightgbm as lgb
            B = lambda p: lgb.Booster(model_file=str(p))
            _M = {"pdf": (B(GATE_MODEL), B(CHOOSE_MODEL)), "ocr": (B(GATE_OCR_MODEL), B(CHOOSE_OCR_MODEL))}
        except Exception:  # noqa: BLE001
            _M = False
    return _M or None


def gate(cheap, ocr: bool = False) -> bool:
    m = models()
    return bool(m) and float(m["ocr" if ocr else "pdf"][0].predict(np.array([cheap]), num_threads=1)[0]) > GATE_THR


SHARE = 0.5   # weight of the same-layout group's mean in a table's own decision


def score(feats, ocr: bool = False) -> float:
    """The chooser's raw output (text layer: P(TATR grid is better); OCR: the expected gain)."""
    m = models()
    return float(m["ocr" if ocr else "pdf"][1].predict(np.array([feats]), num_threads=1)[0]) if m else -1.0


def layout_key(grid):
    """Tables of one document with the same key share a layout: same number of
    columns and the same first-row text (letters only)."""
    if not grid:
        return None
    first = re.sub(r"[^a-z]", "", " ".join(c[0] for c in grid[0]).lower())[:40]
    if not first:
        return None
    return first, max(sum(c[1] for c in r) for r in grid)


def share(records):
    """Same-layout tables of one document read alike: each text-layer table
    that had both readings decides on SHARE x its group's mean chooser output +
    (1 - SHARE) x its own. `records`: dicts with ours, tatr, p, ocr, key; sets
    "use" on each and returns the records whose decision changed."""
    from collections import defaultdict
    groups = defaultdict(list)
    for r in records:
        if not r["ocr"] and r["key"] is not None and r["tatr"]:
            groups[r["key"]].append(r)
    changed = []
    for g in groups.values():
        if len(g) < 2:
            continue
        mean = float(np.mean([r["p"] for r in g]))
        for r in g:
            use = SHARE * mean + (1 - SHARE) * r["p"] > CHOOSE_THR
            if use != r["use"]:
                r["use"] = use
                changed.append(r)
    return changed


def choose(feats, ocr: bool = False) -> bool:
    m = models()
    thr = CHOOSE_OCR_THR if ocr else CHOOSE_THR
    return bool(m) and float(m["ocr" if ocr else "pdf"][1].predict(np.array([feats]), num_threads=1)[0]) > thr
