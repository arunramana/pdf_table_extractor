"""Command line: find the tables in a PDF.

    python -m tablefind report.pdf                      # summary of every page
    python -m tablefind report.pdf --pages 1 3          # pages 1 and 3 (1-based)
    python -m tablefind report.pdf --out out --render   # + JSON, HTML and PNG crops
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pypdfium2 as pdfium

from .api import METHODS, TableFinder
from .ocr import ENGINES, WORDS


def render_area(doc: pdfium.PdfDocument, pno: int, box, pad: float, dpi: int, out_png: Path) -> None:
    """Rasterise only `box` (points from the visible page's top-left) of page `pno`."""
    page = doc[pno - 1]
    try:
        w, h = page.get_size()
        x0, top = max(0.0, box[0] - pad), max(0.0, box[1] - pad)
        x1, bot = min(w, box[2] + pad), min(h, box[3] + pad)
        # pdfium's crop is how much to cut from (left, bottom, right, top)
        bmp = page.render(scale=dpi / 72, crop=(x0, h - bot, w - x1, top))
        bmp.to_pil().save(out_png)
    finally:
        page.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tablefind", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--pages", type=int, nargs="*", help="1-based page numbers (default: all)")
    ap.add_argument("--out", type=Path, help="folder for <name>_tables.json and one HTML file per table")
    ap.add_argument("--render", action="store_true", help="also save a PNG crop of each table (needs pillow)")
    ap.add_argument("--dpi", type=int, default=200, help="render resolution for OCR and PNG crops")
    ap.add_argument("--pad", type=float, default=6.0, help="padding around PNG crops, in points")
    ap.add_argument("--method", choices=METHODS, default="hybrid")
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--words", choices=WORDS, default="auto",
                    help="where words come from: auto (text layer; OCR for scans and pictures), "
                         "pdf (text layer only), image (read every table from its rendered area), "
                         "scan (OCR the whole page, ignore the text layer)")
    ap.add_argument("--ocr-engine", choices=ENGINES, default="rapidocr")
    args = ap.parse_args(argv)

    if args.render and not args.out:
        ap.error("--render needs --out")
    finder = TableFinder(args.method, args.min_score, words=args.words,
                         ocr_engine=args.ocr_engine, dpi=args.dpi)
    doc = pdfium.PdfDocument(str(args.pdf))
    try:
        tables = finder.find(doc, args.pages)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
        report, count = [], {}
        for t in tables:
            count[t.page] = count.get(t.page, 0) + 1
            stem = f"{args.pdf.stem}_p{t.page}_t{count[t.page]}"
            rows = len(t.cells)
            cols = max((len(r) for r in t.rows), default=0)
            src = " (from image)" if t.source == "image" else ""
            print(f"page {t.page}: table {count[t.page]} score={t.score:.2f} {rows}x{cols}{src} "
                  f"box=({', '.join(f'{v:.1f}' for v in t.box)})")
            rec = {"page": t.page, "box": list(t.box), "score": t.score, "source": t.source, "rows": t.rows}
            if args.out:
                html_path = args.out / f"{stem}.html"
                html_path.write_text(t.html, encoding="utf-8")
                rec["html"] = html_path.name
                if args.render:
                    png = args.out / f"{stem}.png"
                    render_area(doc, t.page, t.box, args.pad, args.dpi, png)
                    rec["png"] = png.name
            report.append(rec)
        if not tables:
            print("no tables found")
        if args.out:
            (args.out / f"{args.pdf.stem}_tables.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        doc.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
