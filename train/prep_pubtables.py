"""Turn PubTables-1M structure labels into compact training shards for the
rows-and-columns net (train/train_structure_net.py).

    python train/prep_pubtables.py WORDS_TAR --ann-train DIR --ann-val DIR --out DIR

Inputs (from huggingface.co/datasets/bsmock/pubtables-1m):
  * PubTables-1M-Structure_Table_Words.tar.gz  (read as a stream, never unpacked)
  * PubTables-1M-Structure_Annotations_{Train,Val}.tar.gz, unpacked (Pascal VOC XML)

Only the train and val splits are read. The test split is never used, and
none of the benchmark's datasets (ICDAR-2013, Table-BRGM, FinTabNet) are in
PubTables-1M.

Per table we keep the word boxes (relative to the table's top-left) and the
whitespace bands between neighbouring rows and between neighbouring columns.
A band runs from the last word of one row (column) to the first word of the
next, ignoring words in spanning cells, which would otherwise close every
band they cross.
"""

from __future__ import annotations

import argparse
import json
import pickle
import tarfile
import xml.etree.ElementTree as ET
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

NUMRE = __import__("re").compile(r"^[\$€£(]*[-–+]?[\d.,]+%?\)?$")


def parse_xml(path):
    root = ET.parse(path).getroot()
    objs = {}
    for o in root.iter("object"):
        bb = o.find("bndbox")
        box = [float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
        objs.setdefault(o.find("name").text, []).append(box)
    return objs


def bands(lo_hi_items, word_boxes, axis, spans):
    """Whitespace bands between neighbouring rows (axis=1) or columns (axis=0)."""
    items = sorted(lo_hi_items, key=lambda b: b[axis])
    if len(items) < 2:
        return np.zeros((0, 2), np.float32)
    c = (word_boxes[:, axis] + word_boxes[:, axis + 2]) / 2
    other = (word_boxes[:, 1 - axis] + word_boxes[:, 3 - axis]) / 2
    free = np.ones(len(word_boxes), bool)
    for sb in spans:
        cx = (word_boxes[:, 0] + word_boxes[:, 2]) / 2
        cy = (word_boxes[:, 1] + word_boxes[:, 3]) / 2
        free &= ~((cx >= sb[0]) & (cx <= sb[2]) & (cy >= sb[1]) & (cy <= sb[3]))
    ext = []
    for it in items:
        m = free & (c >= it[axis]) & (c < it[axis + 2]) & (other >= it[1 - axis]) & (other <= it[3 - axis])
        if m.any():
            ext.append((word_boxes[m, axis].min(), word_boxes[m, axis + 2].max()))
        else:
            ext.append(None)
    out = []
    for i in range(len(items) - 1):
        edge = (items[i][axis + 2] + items[i + 1][axis]) / 2
        a = ext[i][1] if ext[i] else None
        z = ext[i + 1][0] if ext[i + 1] else None
        if a is None or z is None or z - a < 0.5:
            a, z = edge - 0.5, edge + 0.5
        out.append((a, z))
    return np.array(out, np.float32)


def one(args):
    name, raw, xml_path, split = args
    try:
        objs = parse_xml(xml_path)
        words = json.loads(raw)
    except Exception:  # noqa: BLE001
        return None
    tb = objs.get("table")
    if not tb or not words:
        return None
    x0, y0, x1, y1 = tb[0]
    wb = np.array([w["bbox"] for w in words], np.float64)
    cx, cy = (wb[:, 0] + wb[:, 2]) / 2, (wb[:, 1] + wb[:, 3]) / 2
    m = (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
    if m.sum() < 2:
        return None
    wb = wb[m]
    texts = [w["text"] for w, k in zip(words, m) if k]
    spans = objs.get("table spanning cell", [])
    rows = bands(objs.get("table row", []), wb, 1, spans)
    cols = bands(objs.get("table column", []), wb, 0, spans)
    hts = wb[:, 3] - wb[:, 1]
    lh = float(np.median(hts))
    rel = (wb - [x0, y0, x0, y0]).astype(np.float32)
    return dict(name=name, split=split, w=x1 - x0, h=y1 - y0, lh=lh, boxes=rel,
                num=np.array([bool(NUMRE.match(t)) for t in texts], bool),
                rows=rows - y0, cols=cols - x0,
                nrows=len(objs.get("table row", [])), ncols=len(objs.get("table column", [])),
                nspans=len(spans))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("words_tar")
    ap.add_argument("--ann-train", required=True)
    ap.add_argument("--ann-val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-frac", type=float, default=1.0, help="keep this share of train tables")
    ap.add_argument("--val-max", type=int, default=5000)
    ap.add_argument("--shard", type=int, default=50000)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, va = Path(a.ann_train), Path(a.ann_val)
    buf, shard, nval, seen = {"train": [], "val": []}, {"train": 0, "val": 0}, 0, 0

    def flush(split, force=False):
        if buf[split] and (force or len(buf[split]) >= a.shard):
            with open(out / f"{split}_{shard[split]:03d}.pkl", "wb") as f:
                pickle.dump(buf[split], f, protocol=5)
            shard[split] += 1
            buf[split] = []

    def jobs():
        nonlocal nval, seen
        with tarfile.open(a.words_tar, "r|gz") as tf:
            for mem in tf:
                if not mem.isfile() or not mem.name.endswith("_words.json"):
                    continue
                name = Path(mem.name).name[:-len("_words.json")]
                seen += 1
                if (tr / f"{name}.xml").exists():
                    if (zlib.crc32(name.encode()) % 10000) >= a.train_frac * 10000:
                        continue
                    split, xp = "train", tr / f"{name}.xml"
                elif (va / f"{name}.xml").exists():
                    if nval >= a.val_max:
                        continue
                    nval += 1
                    split, xp = "val", va / f"{name}.xml"
                else:
                    continue  # test split: never used
                yield name, tf.extractfile(mem).read(), str(xp), split

    n = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one, jobs(), chunksize=64):
            if r is None:
                continue
            buf[r["split"]].append(r)
            flush(r["split"])
            n += 1
            if n % 20000 == 0:
                print(f"{n} tables ({seen} files read)", flush=True)
    flush("train", True)
    flush("val", True)
    print(f"done: {n} tables, {seen} files read", flush=True)


if __name__ == "__main__":
    main()
