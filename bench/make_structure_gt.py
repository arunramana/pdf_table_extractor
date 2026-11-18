"""Attach the answer-key HTML of every table to the detection manifest.

    python bench/make_structure_gt.py data/manifest.jsonl --out data/manifest_struct.jsonl

Adds "html": [...] to each row, aligned with "tables" (None when no answer key
could be matched). Sources:
* ICDAR-2013 / BRGM: html/<doc>_<page0>_<k>.html, whose <table coords="[...]">
  is in page-image pixels (the same image size as the VOC xml). Matched to the
  manifest boxes by IoU.
* FinTabNet: gt_fintabnet_original_test.jsonl (PubTabNet-style tokens). Its
  bbox is bottom-left, relative to the MediaBox origin; converted to our
  top-left visible-page frame, then matched by IoU.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import pypdfium2 as pdfium

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tablefind.geometry import iou  # noqa: E402
from tablefind.loader import visible_box  # noqa: E402

COORDS_RE = re.compile(r'coords="\[([^\]]+)\]"')


def _assign(gt_boxes, cand):
    """cand: list of (box, html). Greedy by IoU >= 0.3."""
    out = [None] * len(gt_boxes)
    pairs = sorted(((iou(g, b), i, j) for i, g in enumerate(gt_boxes)
                    for j, (b, _) in enumerate(cand)), reverse=True)
    used = set()
    for v, i, j in pairs:
        if v < 0.3:
            break
        if out[i] is None and j not in used:
            out[i] = cand[j][1]
            used.add(j)
    return out


def _voc_html(root: Path, row, base: Path):
    stem = Path(row["pdf"]).stem
    p0 = row["page"] - 1
    xml = root / "test" / f"{stem}_{p0}.xml"
    t = ET.parse(xml).getroot()
    iw, ih = float(t.find("size/width").text), float(t.find("size/height").text)
    d = pdfium.PdfDocument(str(base / row["pdf"]))
    pw, ph = d[p0].get_size()
    if row.get("rotation") in (90, 270):
        pw, ph = ph, pw
    d.close()
    cand = []
    for f in sorted((root / "html").glob(f"{stem}_{p0}_*.html")):
        s = f.read_text(encoding="utf-8", errors="replace")
        m = COORDS_RE.search(s)
        if not m:
            continue
        x0, y0, x1, y1 = (float(v) for v in m.group(1).split(","))
        cand.append(((x0 * pw / iw, y0 * ph / ih, x1 * pw / iw, y1 * ph / ih), s))
    return _assign(row["tables"], cand)


def _fin_index(path: Path):
    idx = defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        lines = fh.readlines()
    for line in lines:
        r = json.loads(line)
        stem = r["filename"].replace("/", "_").replace(".pdf", "")
        toks = r["html"]["structure"]["tokens"]
        cells = r["html"]["cells"]
        out, ci = [], 0
        for tk in toks:
            out.append(tk)
            if tk == "<td>" or tk == ">":  # end of an opening <td ...> tag
                if ci < len(cells):
                    out.append("".join(cells[ci]["tokens"]))
                ci += 1
        idx[stem].append((r["bbox"], "".join(out)))
    return idx


def _fin_html(row, base: Path, idx):
    stem = Path(row["pdf"]).stem
    d = pdfium.PdfDocument(str(base / row["pdf"]))
    page = d[0]
    mx0, my0, _, _ = page.get_mediabox()
    vx0, vy0, vx1, vy1 = visible_box(page)
    d.close()
    cand = []
    for (bx0, by0, bx1, by1), h in idx.get(stem, []):
        box = (bx0 + mx0 - vx0, vy1 - (by1 + my0), bx1 + mx0 - vx0, vy1 - (by0 + my0))
        cand.append((box, h))
    return _assign(row["tables"], cand)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = Path(a.manifest).resolve().parent
    fin = base / "fintabnet" / "gt_fintabnet_original_test.jsonl"
    fidx = _fin_index(fin) if fin.exists() else {}
    n = hit = 0
    with open(a.manifest, encoding="utf-8") as fin, open(a.out, "w", encoding="utf-8") as fh:
        for line in fin:
            row = json.loads(line)
            ds = row["dataset"]
            if ds in ("icdar", "brgm"):
                row["html"] = _voc_html(base / "zenodo" / ds, row, base)
            elif ds == "fintabnet":
                row["html"] = _fin_html(row, base, fidx)
            else:
                row["html"] = [None] * len(row["tables"])
            n += len(row["tables"])
            hit += sum(h is not None for h in row["html"])
            fh.write(json.dumps(row) + "\n")
    print(f"answer-key HTML matched for {hit} of {n} tables")


if __name__ == "__main__":
    main()
