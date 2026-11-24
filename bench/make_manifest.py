"""Build bench manifests from the downloaded datasets in data/.

    python bench/make_manifest.py data --out data/manifest.jsonl

Writes one JSON line per page: dataset, pdf (relative to the manifest), page
(1-based), group (pages in one group never split across train and test) and
tables as [x0, top, x1, bottom] in PDF points, top-left origin.

* ICDAR-2013 and Table-BRGM (Zenodo/HF benchmark): Pascal VOC XML per page in
  test/<doc>_<page0>.xml, pixel coords on an image W x H; scaled to points.
  Only pages that have an XML are used (the benchmark only scores those).
* FinTabNet sample: annotations_fintabnet_c/<stem>_tables.json with
  pdf_table_bbox already in points, top-left origin. Grouped by company so the
  rescorer never trains and tests on the same company's filings.
"""

from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pypdfium2 as pdfium


def shown_to_page(box, rot: int, pw: float, ph: float) -> list:
    """A box on the page as shown (turned clockwise by /Rotate `rot`, pw x ph
    points) in the page's own frame, the frame the answer key uses."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tablefind.orient import box_to_page, size
    k = (4 - (rot // 90) % 4) % 4   # /Rotate turns clockwise; views turn counter-clockwise
    return list(box_to_page(box, k, *size(k, pw, ph)))


def voc_set(root: Path, name: str, out_dir: Path):
    rows = []
    pdfs = {p.stem: p for p in (root / "pdfs").glob("*.pdf")}
    missing = 0
    sizes: dict[str, list] = {}
    for xml in sorted((root / "test").glob("*.xml")):
        m = re.match(r"(.+)_(\d+)$", xml.stem)
        doc, page0 = m.group(1), int(m.group(2))
        if doc not in pdfs:
            missing += 1
            continue
        if doc not in sizes:
            d = pdfium.PdfDocument(str(pdfs[doc]))
            sizes[doc] = [(d[i].get_size(), d[i].get_rotation()) for i in range(len(d))]
            d.close()
        if page0 >= len(sizes[doc]):
            missing += 1
            continue
        # the images are of the page as shown (turned by /Rotate); get_size() is that size
        (pw, ph), rot = sizes[doc][page0]
        t = ET.parse(xml).getroot()
        iw = float(t.find("size/width").text)
        ih = float(t.find("size/height").text)
        sx, sy = pw / iw, ph / ih
        tables = []
        for obj in t.findall("object"):
            if obj.find("name").text.strip().lower() != "table":
                continue
            bb = obj.find("bndbox")
            x0, y0, x1, y1 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
            tables.append(shown_to_page([x0 * sx, y0 * sy, x1 * sx, y1 * sy], rot, pw, ph))
        rows.append({"dataset": name, "pdf": str(Path(pdfs[doc]).resolve().relative_to(out_dir.resolve())).replace("\\", "/"),
                     "page": page0 + 1, "group": f"{name}:{doc}", "tables": tables,
                     "rotation": rot})
    print(f"{name}: {len(rows)} pages, {sum(len(r['tables']) for r in rows)} tables, "
          f"{missing} GT pages skipped (no PDF/page)")
    return rows


def fintabnet(root: Path, out_dir: Path):
    rows = []
    for js in sorted((root / "annotations_fintabnet_c").glob("*_tables.json")):
        stem = js.name[: -len("_tables.json")]
        pdf = root / "pdfs" / f"{stem}.pdf"
        if not pdf.exists():
            continue
        tabs = json.loads(js.read_text(encoding="utf-8"))
        boxes = [list(map(float, t["pdf_table_bbox"])) for t in tabs]
        company = stem.split("_")[0]
        rows.append({"dataset": "fintabnet", "pdf": str(pdf.resolve().relative_to(out_dir.resolve())).replace("\\", "/"),
                     "page": 1, "group": f"fintabnet:{company}", "tables": boxes})
    print(f"fintabnet: {len(rows)} pages, {sum(len(r['tables']) for r in rows)} tables")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or a.data / "manifest.jsonl"
    out_dir = out.parent
    rows = []
    for name in ("icdar", "brgm"):
        d = a.data / "zenodo" / name
        if d.exists():
            rows += voc_set(d, name, out_dir)
    if (a.data / "fintabnet").exists():
        rows += fintabnet(a.data / "fintabnet", out_dir)
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} pages to {out}")


if __name__ == "__main__":
    main()
