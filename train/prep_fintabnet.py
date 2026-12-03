"""Turn FinTabNet training pages into shards for the rows-and-columns net,
in the same format as train/prep_pubtables.py.

    python train/prep_fintabnet.py \
        --fin-manifest data/fintabnet_train/manifest.jsonl \
        --fin-gt data/fintabnet_train/gt_fintabnet_original_train.jsonl \
        --out SHARD_DIR

Only FinTabNet's training split is read (the benchmark uses its test split).
Unlike PubTables-1M, the words come from our own PDF reader (load_pdfium and
structure_learned.prep), exactly as at run time. Each word gets its answer-key
cell from FinTabNet's cell boxes; rows and columns are then the whitespace
bands between neighbouring rows and columns, ignoring words in cells that
span several rows or columns.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))

from train_structure import fin_records, fin_tables, word_cells  # noqa: E402

from tablefind._util import NUM_RE as NUMRE  # noqa: E402


def bands(ext):
    """ext: {index: (lo, hi)} -> whitespace bands between neighbouring indexes."""
    ks = sorted(ext)
    out = []
    for a, b in zip(ks, ks[1:]):
        lo, hi = ext[a][1], ext[b][0]
        if hi - lo < 0.5:
            m = (ext[a][1] + ext[b][0]) / 2
            lo, hi = m - 0.5, m + 0.5
        out.append((lo, hi))
    return np.array(out, np.float32).reshape(-1, 2)


def one(t):
    import pypdfium2 as pdfium
    from tablefind.loader import load_pdfium
    from tablefind.structure_learned import prep
    try:
        d = pdfium.PdfDocument(t["pdf"])
        pd = load_pdfium(d, t["page"] - 1)
        d.close()
        P = prep(pd, t["box"])
        if P is None:
            return None
        wm, rate = word_cells(P, t)
        if rate < 0.8:
            return None
        x0, top, x1, bot = P["box"]
        ws = [w for ln in P["lines"] for w in ln]
        rext, cext = {}, {}
        for w in ws:
            if id(w) not in wm:
                continue
            rs, cs = wm[id(w)]
            if len(rs) == 1:
                lo, hi = rext.get(rs[0], (1e9, -1e9))
                rext[rs[0]] = (min(lo, w.top - top), max(hi, w.bottom - top))
            if len(cs) == 1:
                lo, hi = cext.get(cs[0], (1e9, -1e9))
                cext[cs[0]] = (min(lo, w.x0 - x0), max(hi, w.x1 - x0))
        boxes = np.array([(w.x0 - x0, w.top - top, w.x1 - x0, w.bottom - top) for w in ws], np.float32)
        return dict(name=f"{Path(t['pdf']).stem}:{t['box']}", split="train", group=t.get("group"),
                    w=x1 - x0, h=bot - top, lh=float(P["lh"]), boxes=boxes,
                    num=np.array([bool(NUMRE.match(w.text)) for w in ws], bool),
                    rows=bands(rext), cols=bands(cext), nrows=len(rext), ncols=len(cext), nspans=0)
    except Exception:  # noqa: BLE001 - a page we cannot read is skipped
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fin-manifest", required=True)
    ap.add_argument("--fin-gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    base = Path(a.fin_manifest).resolve().parent.parent
    tables = fin_tables(a.fin_manifest, base, fin_records(a.fin_gt))
    print(f"{len(tables)} FinTabNet training tables", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        recs = [r for r in ex.map(one, tables, chunksize=8) if r is not None]
    print(f"{len(recs)} usable (answer key matched to the words)", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "fintabnet_train_000.pkl", "wb") as f:
        pickle.dump(recs, f, protocol=5)


if __name__ == "__main__":
    main()
