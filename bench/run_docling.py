"""Docling baseline (needs `pip install docling`, which pulls in PyTorch).

Runs Docling's table detection on the same pages as run_bench.py and adds its
predictions to an existing results folder, so `run_bench.py score` includes it.

    python bench/run_docling.py manifest.jsonl results/ --limit 200
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import time
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("results")
    ap.add_argument("--limit", type=int, default=200,
                    help="pages (random, same seed every run); Docling is slow")
    args = ap.parse_args()

    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions

    opts = PdfPipelineOptions()
    opts.do_ocr = False              # born-digital PDFs: same input as ours
    opts.do_table_structure = False  # detection only, like ours
    conv = DocumentConverter(format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

    raw_path = Path(args.results) / "raw.pkl"
    with open(raw_path, "rb") as fh:
        data = pickle.load(fh)
    results = data["results"]
    pages = [(r["pdf"], r["page"]) for r in results]
    random.Random(2).shuffle(pages)
    pages = pages[: args.limit]
    by_pdf = defaultdict(list)
    for pdf, p in pages:
        by_pdf[pdf].append(p)

    preds, ms = {}, {}
    # Warm-up so model loading isn't billed to the first page.
    first = next(iter(by_pdf))
    conv.convert(first, page_range=(by_pdf[first][0], by_pdf[first][0]))
    for k, (pdf, ps) in enumerate(by_pdf.items(), 1):
        for p in ps:
            t = time.perf_counter()
            try:
                res = conv.convert(pdf, page_range=(p, p))
                doc = res.document
                h = doc.pages[p].size.height
                boxes = []
                for tab in doc.tables:
                    for prov in tab.prov:
                        if prov.page_no == p:
                            b = prov.bbox.to_top_left_origin(page_height=h)
                            boxes.append(((b.l, b.t, b.r, b.b), 1.0))
            except Exception as e:  # noqa: BLE001
                print("docling failed", pdf, p, e)
                boxes = []
            ms[(pdf, p)] = (time.perf_counter() - t) * 1000
            preds[(pdf, p)] = boxes
        print(f"  {k}/{len(by_pdf)} documents", flush=True)

    for r in results:
        key = (r["pdf"], r["page"])
        if key in preds:
            r["pred"]["docling"] = preds[key]
            r["ms"]["docling"] = ms[key]
    with open(raw_path, "wb") as fh:
        pickle.dump(data, fh)
    print(f"added Docling predictions for {len(preds)} pages")


if __name__ == "__main__":
    main()
