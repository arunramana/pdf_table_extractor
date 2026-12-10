"""Train the two small LightGBM models behind the learned rows and columns
(tablefind/structure_learned.py). Needs lightgbm only; no PyTorch.

    python train/train_structure.py \
        --fin-manifest data/fintabnet_train/manifest.jsonl \
        --fin-gt data/fintabnet_train/gt_fintabnet_original_train.jsonl \
        [--extra data/manifest_struct.jsonl --extra-groups data/dev_groups.json] \
        [--validate data/manifest_struct.jsonl --validate-groups data/dev_groups.json]

Labels come from answer keys: FinTabNet gives each cell's box, so every word
knows its row and column; for HTML-only keys (ICDAR, BRGM) words are matched
to cells by their text. Only pages kept apart from the benchmark may be used
(the FinTabNet training split, and the dev pages listed in dev_groups.json).

For every table:
  * column model: each candidate whitespace gap -> is it exactly one true
    column border?
  * row model: each pair of neighbouring text lines -> does the second start
    a new row?
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import pypdfium2 as pdfium  # noqa: E402

from paper_metrics.grits import html_to_cells  # noqa: E402
from paper_metrics.utils import normalize_cell  # noqa: E402
from tablefind.geometry import iou  # noqa: E402
from tablefind.loader import load_pdfium, visible_box  # noqa: E402
from tablefind.structure_learned import (COL_FEATS, COLS_MODEL, ROW_FEATS, ROWS_MODEL,  # noqa: E402
                                         gutter_cands, prep, row_pairs)

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=20,
              feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=0,
              deterministic=True, num_threads=4)
ROUNDS = 400


# ------------------------------------------------------------ answer keys
def fin_records(path):
    idx = defaultdict(list)
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        stem = r['filename'].replace('/', '_').replace('.pdf', '')
        toks, cells = r['html']['structure']['tokens'], r['html']['cells']
        out, ci = [], 0
        for tk in toks:
            out.append(tk)
            if tk == '<td>' or tk == '>':
                if ci < len(cells):
                    out.append(''.join(cells[ci]['tokens']))
                ci += 1
        idx[stem].append((r['bbox'], ''.join(out), [c.get('bbox') for c in cells]))
    return idx

def fin_tables(manifest, base, idx):
    out = []
    for line in open(manifest):
        row = json.loads(line)
        stem = Path(row['pdf']).stem
        recs = idx.get(stem, [])
        if not recs: continue
        d = pdfium.PdfDocument(str(base / row['pdf'])); page = d[0]
        mx0, my0, _, _ = page.get_mediabox(); vx0, vy0, vx1, vy1 = visible_box(page); d.close()
        conv = lambda b: (b[0]+mx0-vx0, vy1-(b[3]+my0), b[2]+mx0-vx0, vy1-(b[1]+my0))
        cand = [(conv(b), h, [conv(cb) if cb else None for cb in cbs]) for b, h, cbs in recs]
        for g in row['tables']:
            best = max(cand, key=lambda c: iou(g, c[0]))
            if iou(g, best[0]) < 0.5: continue
            cells = html_to_cells(best[1]) or []
            if len(cells) != len(best[2]): continue
            for c, cb in zip(cells, best[2]): c['bbox'] = cb
            out.append(dict(dataset=row['dataset'], group=row.get('group'), pdf=str(base/row['pdf']),
                            page=row['page'], box=tuple(g), html=best[1], cells=cells))
    return out



def html_tables(manifest, groups=None, keep=True):
    """Tables of a structure manifest (bench/make_structure_gt.py output).
    groups/keep: only (keep=True) or all but (keep=False) those groups."""
    base = Path(manifest).resolve().parent
    out = []
    for line in open(manifest, encoding="utf-8"):
        r = json.loads(line)
        if groups is not None and ((r.get("group") in groups) != keep):
            continue
        for b, h in zip(r["tables"], r.get("html", [])):
            if h:
                out.append(dict(dataset=r["dataset"], group=r.get("group"), pdf=str(base / r["pdf"]),
                                page=r["page"], box=tuple(b), html=h, cells=None))
    return out


# --------------------------------------------------- words -> answer-key cells
def _norm(t):
    t = unicodedata.normalize('NFKC', t).lower()
    return re.sub(r'[^0-9a-z%$€£().,\-]', '', t)

def gt_cells(html):
    cells = html_to_cells(normalize_cell(html)) or []
    return sorted(cells, key=lambda c: (min(c['row_nums']), min(c['column_nums'])))

def align(lines, cells):
    """lines: list of list of Word (top->bottom, left->right).
    Returns dict id(word)-> cell index, and match rate (share of GT tokens found)."""
    pool = defaultdict(list)   # token -> [(line, x, word)]
    for li, ln in enumerate(lines):
        for w in ln:
            k = _norm(w.text)
            if k:
                pool[k].append((li, w.x0, w))
    used = set()
    out = {}
    ntok = nhit = 0
    row_line = {}  # GT row -> first line used
    last_first = 0  # first line of the latest GT row seen
    for ci, c in enumerate(cells):
        toks = [_norm(t) for t in c['cell_text'].split()]
        toks = [t for t in toks if t]
        r = min(c['row_nums'])
        lo = row_line.get(r, last_first)
        prev = None
        for t in toks:
            ntok += 1
            cands = [p for p in pool.get(t, []) if id(p[2]) not in used]
            if not cands:
                # PDF word may glue two tokens or split one: try prefix match
                cands = [p for p in (q for v in pool.values() for q in v)
                         if id(p[2]) not in used and len(t) >= 3 and _norm(p[2].text).startswith(t)]
                if not cands:
                    continue
            def cost(p):
                li, x, w = p
                c0 = 0 if li >= lo else 100 + (lo - li) * 10
                c0 += abs(li - lo) * 2
                if prev is not None:
                    c0 += abs(li - prev[0]) * 3 + (0 if x >= prev[1] or li > prev[0] else 5)
                return c0
            best = min(cands, key=cost)
            used.add(id(best[2])); out[id(best[2])] = ci; nhit += 1
            prev = best
            if r not in row_line:
                row_line[r] = best[0]
                last_first = max(last_first, best[0])
    return out, nhit / max(1, ntok)


def word_cells(P, t):
    """id(word) -> (row_nums, column_nums) using cell boxes if known else text."""
    cells = t['cells']
    m = {}
    if cells and any(c.get('bbox') for c in cells):
        for ln in P['lines']:
            for w in ln:
                cx, cy = (w.x0 + w.x1) / 2, (w.top + w.bottom) / 2
                for c in cells:
                    b = c.get('bbox')
                    if b and b[0] - 1 <= cx <= b[2] + 1 and b[1] - 1 <= cy <= b[3] + 1:
                        m[id(w)] = (c['row_nums'], c['column_nums']); break
        n = sum(len(l) for l in P['lines'])
        return m, len(m) / max(1, n)
    cl = gt_cells(t['html'])
    amap, rate = align(P['lines'], cl)
    return {k: (cl[v]['row_nums'], cl[v]['column_nums']) for k, v in amap.items()}, rate


def labels(P, wm):
    lines = P['lines']
    # rows
    lr = []
    for ln in lines:
        rs = [r for w in ln if id(w) in wm for r in wm[id(w)][0]]
        lr.append((min(rs), max(rs)) if rs else None)
    rowy = []
    for k in range(len(lines) - 1):
        a, b = lr[k], lr[k + 1]
        rowy.append(None if a is None or b is None else int(b[0] > a[1]))
    # column boundaries from single-column words
    byc = {}
    for ln in lines:
        for w in ln:
            if id(w) in wm and len(wm[id(w)][1]) == 1:
                byc.setdefault(wm[id(w)][1][0], []).append(w)
    ks = sorted(byc)
    bounds = []
    for c0, c1 in zip(ks, ks[1:]):
        L = sorted(w.x1 for w in byc[c0]); R = sorted(w.x0 for w in byc[c1])
        l = L[int(0.9 * (len(L) - 1))]; r = R[int(0.1 * (len(R) - 1))]
        bounds.append((min(l, r), max(l, r)))
    return rowy, bounds


def gutter_labels(cands, bounds):
    """1 if the gap holds exactly one true column boundary."""
    y = []
    for gx0, gx1, _ in cands:
        hits = 0
        for l, r in bounds:
            if min(gx1, r) - max(gx0, l) > -0.5:
                hits += 1
        y.append(int(hits == 1))
    return y


# ------------------------------------------------------------------ samples
SCAN_PAD = 24.0   # margin (points) read round a table when its words come from a simulated scan


def scan_page(t):
    """The table's area read with OCR from a simulated scan (preset t["scan"],
    bench/degrade.py), as scan mode reads it: padded, straightened, turned
    upright. Words only inside that area."""
    import degrade
    from tablefind import ocr
    from tablefind.loader import PageData
    degrade.install_cache()
    if not getattr(ocr.render, "_degraded", False):
        degrade.install("typical")
    degrade.use(t["scan"])
    doc = pdfium.PdfDocument(t["pdf"])
    doc._tf_name = Path(t["pdf"]).name
    i = t["page"] - 1
    W, H, rot = ocr._page_info(doc, i)
    b = t["box"]
    reg = (max(0.0, b[0] - SCAN_PAD), max(0.0, b[1] - SCAN_PAD), min(W, b[2] + SCAN_PAD), min(H, b[3] + SCAN_PAD))
    views: list = []
    ocr._add_read(views, ocr.read_area(ocr.render(doc, i, reg, ocr.DPI, pad=0.0), W, H), W, H, rot, 1)
    doc.close()
    views = [v for v in views if v.turn == 0]
    return views[0] if views else PageData(W, H)


def sample(t):
    try:
        if t.get("scan"):
            pd = scan_page(t)
        else:
            pd = load_pdfium(pdfium.PdfDocument(t["pdf"]), t["page"] - 1)
        P = prep(pd, t["box"])
        if P is None:
            return None
        wm, rate = word_cells(P, t)
        if rate < 0.8:
            return None
        rowy, bounds = labels(P, wm)
        cands = gutter_cands(P)
        # rows are described with the true column borders while training
        rX = row_pairs(P, [(l + r) / 2 for l, r in bounds])
        return dict(table=t, gX=[c[2] for c in cands], gy=gutter_labels(cands, bounds), rX=rX, ry=rowy)
    except Exception:  # noqa: BLE001 - a page we cannot read is skipped
        return None


def samples(tables, workers):
    with ProcessPoolExecutor(workers) as ex:
        return [s for s in ex.map(sample, tables, chunksize=8) if s]


def fit(smp, key, names):
    import lightgbm as lgb
    X = np.array([f for s in smp for f, y in zip(s[key + "X"], s[key + "y"]) if y is not None])
    y = np.array([y for s in smp for y in s[key + "y"] if y is not None])
    print(f"  {key}: {len(y)} examples, {y.mean():.1%} positive")
    return lgb.train(PARAMS, lgb.Dataset(X, y, feature_name=names), ROUNDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fin-manifest", required=True)
    ap.add_argument("--fin-gt", required=True)
    ap.add_argument("--extra", help="structure manifest whose --extra-groups pages are added to training")
    ap.add_argument("--extra-groups")
    ap.add_argument("--validate", help="structure manifest to score on (only --validate-groups pages)")
    ap.add_argument("--validate-groups")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", default=str(COLS_MODEL.parent))
    ap.add_argument("--scan", nargs="*", default=None,
                    help="read each table with OCR from a simulated scan, one copy per preset "
                         "(clean, good, typical, poor); also the text layer if 'pdf' is listed")
    ap.add_argument("--scan-mix", action="store_true",
                    help="with --scan: every table from the text layer plus one scan, presets taken in turn")
    ap.add_argument("--limit", type=int, default=0, help="first N training tables only")
    a = ap.parse_args()

    base = Path(a.fin_manifest).resolve().parent.parent
    tables = fin_tables(a.fin_manifest, base, fin_records(a.fin_gt))
    if a.extra:
        tables += html_tables(a.extra, set(json.load(open(a.extra_groups))), keep=True)
    if a.limit:
        tables = tables[: a.limit]
    if a.scan and a.scan_mix:   # each table once from the text layer, once from one preset in turn
        sc = [p for p in a.scan if p != "pdf"]
        tables = [dict(t, scan=None) for t in tables] + [dict(t, scan=sc[i % len(sc)]) for i, t in enumerate(tables)]
    elif a.scan:
        tables = [dict(t, scan=None if p == "pdf" else p) for t in tables for p in a.scan]
    print(f"{len(tables)} training tables")
    smp = samples(tables, a.workers)
    print(f"{len(smp)} usable (answer key matched to the words)")
    cols, rows = fit(smp, "g", COL_FEATS), fit(smp, "r", ROW_FEATS)
    out = Path(a.out_dir)
    cols.save_model(str(out / COLS_MODEL.name))
    rows.save_model(str(out / ROWS_MODEL.name))
    print(f"saved {out / COLS_MODEL.name} and {out / ROWS_MODEL.name}")

    if a.validate:
        from run_structure import _pair_scores
        from tablefind import structure_learned as L
        from structure_rules import read_table_rules
        from tablefind.structure import read_table, to_html
        L._MODELS = (cols, rows)
        val = html_tables(a.validate, set(json.load(open(a.validate_groups))), keep=True)
        res = defaultdict(list)
        for t in val:
            pd = load_pdfium(pdfium.PdfDocument(t["pdf"]), t["page"] - 1)
            for m in ("rules", "learned"):
                grid = (read_table_rules(pd, t["box"]) if m == "rules" else read_table(pd, t["box"], m))[1]
                res[t["dataset"], m].append(_pair_scores((to_html(grid), t["html"])))
        print("validation on answer-key boxes (mean GriTS-Top / GriTS-Con / TEDS):")
        for (ds, m), v in sorted(res.items()):
            print(f"  {ds:10s} {m:8s} n={len(v):4d}  " + " / ".join(f"{x:.3f}" for x in np.mean(v, 0)))


if __name__ == "__main__":
    main()
