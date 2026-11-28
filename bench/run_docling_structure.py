"""Docling's tables (TableFormer on, OCR off) on the benchmark pages, scored like ours.

Needs Docling, which pulls in PyTorch; keep it in its own environment:

    python -m venv .venv-docling
    .venv-docling/Scripts/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    .venv-docling/Scripts/pip install docling
    .venv-docling/Scripts/python bench/run_docling_structure.py data/manifest_struct.jsonl \
        --out results/docling --exclude-groups data/dev_groups.json --threads 2 --shard 0/4
    (one process per shard, 0/4 .. 3/4, then:)
    python bench/run_structure.py score results/docling --dev-groups data/dev_groups.json

Each shard writes raw_<i>.pkl; `--merge` joins them into raw.pkl in the format
`run_structure.py score` reads (method "docling"). Pages are shuffled with a
fixed seed, so `--limit N` takes the same N pages as `bench/run_timing.py`.
Time per page is wall time for `DocumentConverter.convert` on that one page,
after one untimed warm-up page.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import random
import time
from pathlib import Path


def pages(manifest: str, exclude_groups: str | None, limit: int, datasets=None):
    """Manifest rows, shuffled with a fixed seed (shared with run_timing.py)."""
    rows = [json.loads(l) for l in open(manifest, encoding="utf-8") if l.strip()]
    if datasets:
        rows = [r for r in rows if r["dataset"] in datasets]
    if exclude_groups:
        dev = set(json.load(open(exclude_groups, encoding="utf-8")))
        rows = [r for r in rows if r.get("group") not in dev]
    random.Random(2).shuffle(rows)
    return rows[:limit] if limit else rows


def merge(out: Path):
    results = []
    for f in sorted(glob.glob(str(out / "raw_*.pkl"))):
        with open(f, "rb") as fh:
            results += pickle.load(fh)
    with open(out / "raw.pkl", "wb") as fh:
        pickle.dump({"results": results, "methods": ["docling"]}, fh)
    print(f"merged {len(results)} pages into {out / 'raw.pkl'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--out", default="results/docling")
    ap.add_argument("--exclude-groups", default=None)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes every n-th page")
    ap.add_argument("--merge", action="store_true", help="join the shards' files and exit")
    a = ap.parse_args()
    out = Path(a.out)
    if a.merge:
        merge(out)
        return
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    import torch
    torch.set_num_threads(a.threads)
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import AcceleratorOptions, PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = False                 # born-digital PDFs: same input as ours
    opts.do_table_structure = True      # rows and columns with TableFormer
    opts.accelerator_options = AcceleratorOptions(num_threads=a.threads, device="cpu")
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

    base = Path(a.manifest).resolve().parent
    rows = pages(a.manifest, a.exclude_groups, a.limit, a.datasets)
    i, n = map(int, a.shard.split("/"))
    rows = rows[i::n]
    first = rows[0]
    conv.convert(str(base / first["pdf"]), page_range=(first["page"], first["page"]))  # warm-up
    results = []
    for k, r in enumerate(rows, 1):
        pdf, p = str((base / r["pdf"]).resolve()), r["page"]
        t = time.perf_counter()
        boxes, html, err = [], [], {}
        try:
            doc = conv.convert(pdf, page_range=(p, p)).document
            h = doc.pages[p].size.height
            for tab in doc.tables:
                for prov in tab.prov:
                    if prov.page_no == p:
                        b = prov.bbox.to_top_left_origin(page_height=h)
                        boxes.append(((b.l, b.t, b.r, b.b), 1.0))
                        html.append(tab.export_to_html(doc=doc))
        except Exception as e:  # noqa: BLE001 - a crash counts as "found nothing"
            err = {"docling": f"{type(e).__name__}: {e}"[:200]}
        results.append({"pdf": pdf, "page": p, "dataset": r["dataset"], "group": r.get("group", pdf),
                        "gt": [tuple(b) for b in r["tables"]], "gt_html": r["html"],
                        "pred": {"docling": boxes}, "html": {"docling": html},
                        "ms": {"docling": (time.perf_counter() - t) * 1000}, "err": err})
        if k % 20 == 0:
            print(f"  {k}/{len(rows)}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"raw_{i}.pkl", "wb") as fh:
        pickle.dump(results, fh)
    ms = sorted(r["ms"]["docling"] for r in results)
    print(f"docling: {len(ms)} pages, median {ms[len(ms) // 2]:.0f} ms, mean {sum(ms) / len(ms):.0f} ms")


if __name__ == "__main__":
    main()
