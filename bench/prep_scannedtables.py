"""Turn the HF dataset lschiemanowski/scannedtables (test + validation splits)
into one-page PDFs plus a JSONL answer key, for scoring words="scan" on real
scans.

    python bench/prep_scannedtables.py test.parquet val.parquet --out data/scannedtables

Each crop (rendered at 300 dpi, upright) is placed on a page at least US Letter
size, half an inch from the top-left corner.
Kept: crops holding exactly one table. The answer key is the transcription's
<table> with the title line, footnote rows (tfoot), <sup> tags and data-*
attributes removed, so it matches what a table finder can return.
All real scans are kept; born-digital crops are sampled (seed 0) for a
same-labels comparison.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

COLS = ["region_id", "medium", "region_status", "transcription", "document_id", "image", "split"]


def clean_html(tr: str) -> str | None:
    tables = re.findall(r"<table\b.*?</table>", tr, flags=re.S)
    if len(tables) != 1:
        return None
    h = tables[0]
    h = re.sub(r"<tfoot>.*?</tfoot>", "", h, flags=re.S)
    h = re.sub(r"</?sup>", "", h)
    h = re.sub(r'\s+data-[a-z]+="[^"]*"', "", h)
    h = re.sub(r">\s+<", "><", h)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquets", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--born-digital", type=int, default=150)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "pdfs").mkdir(parents=True, exist_ok=True)
    rows = []
    for f in a.parquets:
        t = pq.read_table(f, columns=COLS).to_pylist()
        rows += [r for r in t if r["region_status"] == "tables"]
    keep = [r for r in rows if r["medium"] == "scanned"]
    bd = [r for r in rows if r["medium"] == "born_digital"]
    random.Random(0).shuffle(bd)
    keep += bd[: a.born_digital]
    n = 0
    with open(out / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for r in keep:
            html = clean_html(r["transcription"] or "")
            if html is None:
                continue
            img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("L")
            # Put the crop on a page (at least US Letter, half-inch margin), filled
            # with the crop's own border colour, so the finder sees a page.
            W, H = img.size
            PW, PH = max(2550, W + 300), max(3300, H + 300)
            border = list(img.crop((0, 0, W, 4)).getdata()) + list(img.crop((0, H - 4, W, H)).getdata())
            page = Image.new("L", (PW, PH), sorted(border)[len(border) // 2])
            page.paste(img, (150, 150))
            name = re.sub(r"[^A-Za-z0-9_.-]", "_", r["region_id"]) + ".pdf"
            page.save(out / "pdfs" / name, resolution=300.0)
            k = 72 / 300
            fh.write(json.dumps({"dataset": r["medium"], "pdf": f"pdfs/{name}", "page": 1,
                                 "group": f"{r['medium']}:{r['document_id']}",
                                 "tables": [[150 * k, 150 * k, (150 + W) * k, (150 + H) * k]],
                                 "html": [html]}) + "\n")
            n += 1
    print(f"wrote {n} crops")


if __name__ == "__main__":
    main()
