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

from .api import TableFinder
from .ocr import ENGINES, SCANS, WORDS


def render_area(doc: pdfium.PdfDocument, pno: int, box, pad: float, dpi: int, out_png: Path,
                rotation: int = 0) -> None:
    """Rasterise only `box` (points from the visible page's top-left, in the
    page's own frame) of page `pno`, turned by `rotation` degrees
    counter-clockwise so a sideways table comes out upright."""
    from .loader import visible_box
    page = doc[pno - 1]
    try:
        x0, y0, x1, y1 = visible_box(page)
        w, h = x1 - x0, y1 - y0
        rot = page.get_rotation() % 360
        bx0, top = max(0.0, box[0] - pad), max(0.0, box[1] - pad)
        bx1, bot = min(w, box[2] + pad), min(h, box[3] + pad)
        s = dpi / 72
        # undo the page's /Rotate, so the image is in the page's own frame
        img = page.render(scale=s, rotation=(360 - rot) % 360).to_pil()
        img = img.crop((int(bx0 * s), int(top * s), int(bx1 * s + 0.999), int(bot * s + 0.999)))
        if rotation % 360:
            img = img.rotate(rotation, expand=True)
        img.save(out_png)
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
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--words", choices=WORDS, default="auto",
                    help="where words come from: auto (text layer; OCR for scans and pictures), "
                         "pdf (text layer only), image (read every table from its rendered area), "
                         "scan (OCR the whole page, ignore the text layer)")
    ap.add_argument("--ocr-engine", choices=ENGINES, default="rapidocr")
    ap.add_argument("--fallback", nargs="?", const="unsure", choices=("unsure", "all"),
                    help="Table Transformer for rows and columns of unsure tables, or of all tables "
                         "(needs its model file)")
    ap.add_argument("--scan", choices=SCANS, help="scanned pages: detect (find tables, then OCR "
                    "only them; default) or page (OCR the whole page)")
    ap.add_argument("--ocr-threads", type=int, help="OCR threads, 0 for every core (default)")
    ap.add_argument("--tatr-model", type=Path, help="Table Transformer ONNX file for --fallback "
                    "(default ~/.cache/tablefind/tatr_structure.onnx)")
    args = ap.parse_args(argv)

    if args.render and not args.out:
        ap.error("--render needs --out")
    finder = TableFinder(min_score=args.min_score, words=args.words,
                         ocr_engine=args.ocr_engine, dpi=args.dpi,
                         fallback={'unsure': True, 'all': 'all'}.get(args.fallback),
                         scan=args.scan, ocr_threads=args.ocr_threads, tatr_model=args.tatr_model)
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
            src += f" (turned {t.rotation} degrees)" if t.rotation else ""
            print(f"page {t.page}: table {count[t.page]} score={t.score:.2f} {rows}x{cols}{src} "
                  f"box=({', '.join(f'{v:.1f}' for v in t.box)})")
            rec = {"page": t.page, "box": list(t.box), "score": t.score, "source": t.source,
                   "rotation": t.rotation, "rows": t.rows}
            if args.out:
                html_path = args.out / f"{stem}.html"
                html_path.write_text(t.html, encoding="utf-8")
                rec["html"] = html_path.name
                if args.render:
                    png = args.out / f"{stem}.png"
                    render_area(doc, t.page, t.box, args.pad, args.dpi, png, t.rotation)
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
