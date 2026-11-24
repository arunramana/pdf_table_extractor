"""Make a test set of sideways and upside-down pages from benchmark pages.

    python bench/make_rotated.py data/scan_subset.jsonl data/rotated --n 40
    python bench/make_rotated.py data/scan_dev.jsonl data/rotated_dev --n 20

The benchmarks have few turned pages (nine BRGM and ICDAR pages printed
landscape), so this draws each of `--n` source pages (spread over the
datasets, seed 0) again, turned, and writes `<out>/manifest.jsonl` with the
answer key moved along (same format as data/manifest_struct.jsonl; `group`
is the source page's, so dev pages stay dev pages). Dataset names say how
the page was made:

* `turn90`, `turn180`, `turn270`: the page's content turned by that many
  degrees counter-clockwise, on a page that fits it (no /Rotate). Its text
  runs up, upside down or down.
* `turn0`: the page drawn the same way but not turned, as the yardstick.
* `landscape`: the content turned 90 degrees and the page given /Rotate 90,
  so a viewer shows it upright: how reports print landscape tables. The text
  runs up in the page's own frame, which the answer key uses.
* `mixed`: an upright page with a second page turned sideways beside it (to
  its right), as one page: a sideways table next to upright ones.

Scan mode reads the same PDFs from pixels (TABLEFIND_WORDS=scan, and
TABLEFIND_DEGRADE for simulated scans).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tablefind.orient import box_to_view, size  # noqa: E402


def _visible(page) -> pymupdf.Rect:
    """The source page's visible area (CropBox), in which the answer key is
    measured, in the unrotated frame."""
    return page.cropbox


def _place(dst, rect, src, pno, k):
    """Draw page `pno` of `src` into `rect` of `dst`, turned by k quarter
    turns counter-clockwise (as pymupdf's rotate turns)."""
    dst.show_pdf_page(rect, src, pno, rotate=90 * k)


def _turn_boxes(boxes, k, W, H, dx=0.0, dy=0.0):
    """Boxes of a W x H page as they lie once the page is turned by k and
    moved by (dx, dy)."""
    out = []
    for b in boxes:
        # a view turned by k of the page is exactly the turned page
        x0, t, x1, bt = box_to_view(b, k, W, H)
        out.append([x0 + dx, t + dy, x1 + dx, bt + dy])
    return out


def make(rows, out: Path, n: int, seed: int = 0):
    by_ds = defaultdict(list)
    for r in rows:
        if r["tables"] and not r.get("rotation"):
            by_ds[r["dataset"]].append(r)
    rng = random.Random(seed)
    pick = []
    names = sorted(by_ds)
    for ds in names:
        rng.shuffle(by_ds[ds])
    while len(pick) < n and any(by_ds.values()):
        for ds in names:
            if by_ds[ds] and len(pick) < n:
                pick.append(by_ds[ds].pop())
    out.mkdir(parents=True, exist_ok=True)
    (out / "pdfs").mkdir(exist_ok=True)
    man = []
    for i, r in enumerate(pick):
        src = pymupdf.open(r["_pdf"])
        sp = src[r["page"] - 1]
        vis = _visible(sp)
        W, H = vis.width, vis.height
        stem = f"r{i:03d}_{r['dataset']}"

        def write(doc, name, ds, tables, rotation=0, html=r["html"], group=r["group"]):
            f = out / "pdfs" / f"{stem}_{name}.pdf"
            doc.save(f, garbage=3, deflate=True)
            doc.close()
            man.append({"dataset": ds, "pdf": f"pdfs/{f.name}", "page": 1, "group": group,
                        "tables": tables, "rotation": rotation, "html": html,
                        "source": f"{r['pdf']}#{r['page']}", "_src_tables": r["tables"]})

        for k in (0, 1, 2, 3):
            doc = pymupdf.open()
            w, h = size(k, W, H)
            pg = doc.new_page(width=w, height=h)
            _place(pg, pg.rect, src, r["page"] - 1, k)
            write(doc, f"turn{90 * k}", f"turn{90 * k}", _turn_boxes(r["tables"], k, W, H))
        # landscape: content turned 90 degrees, /Rotate 90 shows it upright
        doc = pymupdf.open()
        pg = doc.new_page(width=H, height=W)
        _place(pg, pg.rect, src, r["page"] - 1, 1)
        pg.set_rotation(90)
        write(doc, "landscape", "landscape", _turn_boxes(r["tables"], 1, W, H), 90)
        # mixed: this page upright, the next pick turned sideways on its right
        o = pick[(i + 1) % len(pick)]
        osrc = pymupdf.open(o["_pdf"])
        ovis = _visible(osrc[o["page"] - 1])
        OW, OH = ovis.width, ovis.height
        k = 1 if i % 2 == 0 else 3
        ow, oh = size(k, OW, OH)
        gap = 18.0
        doc = pymupdf.open()
        pg = doc.new_page(width=W + gap + ow, height=max(H, oh))
        pg.show_pdf_page(pymupdf.Rect(0, 0, W, H), src, r["page"] - 1)
        rect = pymupdf.Rect(W + gap, 0, W + gap + ow, oh)
        _place(pg, rect, osrc, o["page"] - 1, k)
        tables = [list(b) for b in r["tables"]] + _turn_boxes(o["tables"], k, OW, OH, W + gap, 0.0)
        write(doc, "mixed", "mixed", tables, 0, r["html"] + o["html"])
        osrc.close()
        src.close()
    with open(out / "manifest.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for m in man:
            fh.write(json.dumps({k: v for k, v in m.items() if k != "_src_tables"},
                                ensure_ascii=False) + "\n")
    print(f"{len(pick)} source pages -> {len(man)} pages in {out}")
    return man


def _texts_in(words, b):
    return sorted(t for (x0, t0, x1, b1), t in words
                  if b[0] - 2 <= (x0 + x1) / 2 <= b[2] + 2 and b[1] - 2 <= (t0 + b1) / 2 <= b[3] + 2)


def _page_words(path, page):
    import pypdfium2 as pdfium
    from tablefind.loader import load_views
    from tablefind.orient import view_box_to_page
    doc = pdfium.PdfDocument(str(path))
    try:
        views = load_views(doc, page - 1)
        # each word once: from the view whose direction it was read in
        out = [(view_box_to_page(v, (w.x0, w.top, w.x1, w.bottom)), w.text)
               for v in views[1:] for w in v.words]
        seen = {t for _, t in out}
        return out + [(view_box_to_page(views[0], (w.x0, w.top, w.x1, w.bottom)), w.text)
                      for w in views[0].words if w.text not in seen]
    finally:
        doc.close()


def check(man, out: Path, base: Path):
    """The answer key must still sit on the tables: the words inside each
    moved box are the words inside the source box."""
    from collections import Counter
    bad = 0
    for m in man:
        src_pdf, src_page = m["source"].rsplit("#", 1)
        got = _page_words(out / m["pdf"], 1)
        ref = _page_words(base / src_pdf, int(src_page))
        if m["dataset"] == "mixed":
            continue   # two sources; their boxes are checked in the other variants
        for b, rb in zip(m["tables"], m["_src_tables"]):
            a, c = Counter(_texts_in(got, b)), Counter(_texts_in(ref, rb))
            share = sum((a & c).values()) / max(1, sum(c.values()))
            if share < 0.8:
                bad += 1
                print(f"  answer box off ({share:.2f} of its words):", m["pdf"], [round(v) for v in b])
    print(f"checked {len(man)} pages, {bad} answer boxes off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    base = Path(a.manifest).resolve().parent
    rows = [json.loads(l) for l in open(a.manifest, encoding="utf-8") if l.strip()]
    for r in rows:
        r["_pdf"] = str(base / r["pdf"])
    man = make(rows, a.out, a.n)
    check(man, a.out, base)


if __name__ == "__main__":
    main()
