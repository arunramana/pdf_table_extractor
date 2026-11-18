"""Guess where tables are on a PDF page and render only those areas.

Step 1 of the plan in PROJECT_BRIEF.md: no full-page rendering. We read the
PDF's own words and drawn lines with pdfplumber, guess table areas from them,
then ask pdfium to rasterise only the guessed rectangle.

Signals used (the guesser is meant to be generous):
  * ruled:   clusters of drawn horizontal + vertical lines / rect edges
  * aligned: runs of text lines split into 2+ columns whose starts line up
  * caption: a "Table N" caption just above or below an area boosts its score

Usage:
    python guess_table.py file.pdf                 # all pages
    python guess_table.py file.pdf --pages 1 3     # pages 1 and 3 (1-based)
    python guess_table.py file.pdf --out out --dpi 200 --all
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, asdict, field
from pathlib import Path
from statistics import median

import pdfplumber
import pypdfium2 as pdfium

CAPTION_RE = re.compile(r"^\s*(table|tab\.)\s*[0-9IVXivx]+", re.IGNORECASE)


@dataclass
class Box:
    x0: float
    top: float
    x1: float
    bottom: float

    @property
    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.bottom - self.top)

    def union(self, o: "Box") -> "Box":
        return Box(min(self.x0, o.x0), min(self.top, o.top),
                   max(self.x1, o.x1), max(self.bottom, o.bottom))

    def overlap_ratio(self, o: "Box") -> float:
        """Intersection area over the smaller box's area."""
        ix = max(0.0, min(self.x1, o.x1) - max(self.x0, o.x0))
        iy = max(0.0, min(self.bottom, o.bottom) - max(self.top, o.top))
        small = min(self.area, o.area) or 1.0
        return ix * iy / small

    def near(self, o: "Box", gap: float) -> bool:
        return not (self.x1 + gap < o.x0 or o.x1 + gap < self.x0 or
                    self.bottom + gap < o.top or o.bottom + gap < self.top)

    def pad(self, p: float, w: float, h: float) -> "Box":
        return Box(max(0, self.x0 - p), max(0, self.top - p),
                   min(w, self.x1 + p), min(h, self.bottom + p))


@dataclass
class Candidate:
    page: int
    box: Box
    score: float
    signals: list[str] = field(default_factory=list)
    rows: int = 0
    cols: int = 0


# --------------------------------------------------------------------------
# Signal 1: drawn lines
# --------------------------------------------------------------------------
def _edges(page) -> tuple[list[Box], list[Box]]:
    """Horizontal and vertical segments from lines and thin/edged rects."""
    horiz, vert = [], []
    for e in page.edges:  # pdfplumber already explodes rects/curves into edges
        b = Box(e["x0"], e["top"], e["x1"], e["bottom"])
        if e.get("orientation") == "h" and b.x1 - b.x0 > 5:
            horiz.append(b)
        elif e.get("orientation") == "v" and b.bottom - b.top > 5:
            vert.append(b)
    return horiz, vert


def _cluster(boxes: list[Box], gap: float) -> list[list[Box]]:
    """Group boxes that touch (within gap) into connected clusters."""
    clusters: list[list[Box]] = []
    bounds: list[Box] = []
    for b in boxes:
        hits = [i for i, cb in enumerate(bounds) if cb.near(b, gap)]
        if not hits:
            clusters.append([b])
            bounds.append(b)
            continue
        first = hits[0]
        clusters[first].append(b)
        bounds[first] = bounds[first].union(b)
        for i in reversed(hits[1:]):  # merge other touched clusters
            clusters[first].extend(clusters.pop(i))
            bounds[first] = bounds[first].union(bounds.pop(i))
    # one more pass in case merges created new contacts
    changed = True
    while changed:
        changed = False
        for i in range(len(bounds)):
            for j in range(i + 1, len(bounds)):
                if bounds[i].near(bounds[j], gap):
                    clusters[i].extend(clusters.pop(j))
                    bounds[i] = bounds[i].union(bounds.pop(j))
                    changed = True
                    break
            if changed:
                break
    return clusters


def ruled_candidates(page, pno: int) -> list[Candidate]:
    horiz, vert = _edges(page)
    out = []
    for cl in _cluster(horiz + vert, gap=3):
        h = [b for b in cl if b in horiz]
        v = [b for b in cl if b in vert]
        # Full grid, or "booktabs" style (3+ horizontal rules, no verticals).
        if len(h) >= 2 and len(v) >= 2:
            score = 0.6 + min(0.3, 0.03 * (len(h) + len(v)))
            sig = "ruled-grid"
        elif len(h) >= 3:
            score = 0.4
            sig = "ruled-hlines"
        else:
            continue
        box = cl[0]
        for b in cl[1:]:
            box = box.union(b)
        if box.area < 400:  # tiny boxes are decorations
            continue
        rows = len({round(b.top) for b in h}) - 1
        cols = max(0, len({round(b.x0) for b in v}) - 1)
        out.append(Candidate(pno, box, score, [sig], rows, cols))
    return out


# --------------------------------------------------------------------------
# Signal 2: text aligned in columns
# --------------------------------------------------------------------------
def _text_lines(words: list[dict]) -> list[list[dict]]:
    """Group words into visual lines by vertical overlap."""
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if lines:
            last = lines[-1]
            ref = last[0]
            ov = min(ref["bottom"], w["bottom"]) - max(ref["top"], w["top"])
            if ov > 0.5 * min(ref["bottom"] - ref["top"], w["bottom"] - w["top"]):
                last.append(w)
                continue
        lines.append([w])
    for ln in lines:
        ln.sort(key=lambda w: w["x0"])
    return lines


def _segments(line: list[dict], gap: float) -> list[Box]:
    """Split a text line into cells wherever the horizontal gap is large."""
    segs: list[Box] = []
    for w in line:
        b = Box(w["x0"], w["top"], w["x1"], w["bottom"])
        if segs and b.x0 - segs[-1].x1 < gap:
            segs[-1] = segs[-1].union(b)
        else:
            segs.append(b)
    return segs


def _aligned(a: list[Box], b: list[Box], tol: float) -> int:
    """How many column edges (left, right or centre) the two rows share."""
    def keys(segs):
        return [(s.x0, s.x1, (s.x0 + s.x1) / 2) for s in segs]
    n = 0
    for ka in keys(a):
        if any(min(abs(ka[i] - kb[i]) for i in range(3)) < tol for kb in keys(b)):
            n += 1
    return n


def aligned_candidates(page, pno: int) -> list[Candidate]:
    words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
    if not words:
        return []
    heights = [w["bottom"] - w["top"] for w in words]
    lh = median(heights) or 10.0
    col_gap = 1.2 * lh            # a "wide" gap between words = new cell
    tol = 0.8 * lh                # column alignment tolerance

    lines = _text_lines(words)
    rows = [(ln, _segments(ln, col_gap)) for ln in lines]

    out: list[Candidate] = []
    run: list[tuple[list[dict], list[Box]]] = []

    def flush():
        if len(run) >= 3:
            ncols = [len(s) for _, s in run]
            box = None
            for _, segs in run:
                for s in segs:
                    box = s if box is None else box.union(s)
            numeric = sum(bool(re.search(r"\d", w["text"]))
                          for ln, _ in run for w in ln)
            total = sum(len(ln) for ln, _ in run) or 1
            score = 0.3 + min(0.3, 0.03 * len(run)) + 0.2 * numeric / total
            out.append(Candidate(pno, box, round(score, 3), ["aligned-text"],
                                 len(run), int(median(ncols))))
        run.clear()

    prev_bottom = None
    for ln, segs in rows:
        top = min(w["top"] for w in ln)
        big_jump = prev_bottom is not None and top - prev_bottom > 2.5 * lh
        multi = len(segs) >= 2
        if multi and run and not big_jump and _aligned(run[-1][1], segs, tol) >= 2:
            run.append((ln, segs))
        elif multi:
            flush()
            run.append((ln, segs))
        else:
            # A single-segment line (e.g. a wrapped cell) may sit inside a
            # table; allow one, only if the line after continues the run.
            flush()
        prev_bottom = max(w["bottom"] for w in ln)
    flush()
    return out


# --------------------------------------------------------------------------
# Combine
# --------------------------------------------------------------------------
def _caption_boost(page, cands: list[Candidate]) -> None:
    lines = _text_lines(page.extract_words())
    caps = []
    for ln in lines:
        text = " ".join(w["text"] for w in ln)
        if CAPTION_RE.match(text):
            caps.append(Box(min(w["x0"] for w in ln), min(w["top"] for w in ln),
                            max(w["x1"] for w in ln), max(w["bottom"] for w in ln)))
    for c in cands:
        for cap in caps:
            if c.box.near(cap, 30):
                c.score = round(min(1.0, c.score + 0.15), 3)
                c.signals.append("caption")
                break


def _merge(cands: list[Candidate]) -> list[Candidate]:
    """Merge candidates that overlap heavily, keeping the stronger signals."""
    cands = sorted(cands, key=lambda c: -c.score)
    kept: list[Candidate] = []
    for c in cands:
        for k in kept:
            if k.box.overlap_ratio(c.box) > 0.5:
                k.box = k.box.union(c.box)
                k.score = round(min(1.0, max(k.score, c.score) + 0.1), 3)
                k.signals = sorted(set(k.signals) | set(c.signals))
                k.rows, k.cols = max(k.rows, c.rows), max(k.cols, c.cols)
                break
        else:
            kept.append(c)
    return sorted(kept, key=lambda c: -c.score)


def guess_tables(page, pno: int) -> list[Candidate]:
    cands = ruled_candidates(page, pno) + aligned_candidates(page, pno)
    _caption_boost(page, cands)
    return _merge(cands)


# --------------------------------------------------------------------------
# Render only the guessed area
# --------------------------------------------------------------------------
def render_area(pdf_path: Path, pno: int, box: Box, page_w: float, page_h: float,
                dpi: int, out_png: Path) -> None:
    """Rasterise only `box` (pdfplumber top-left coords) of page `pno`."""
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        pg = doc[pno - 1]
        # pdfium's crop = how much to cut from (left, bottom, right, top).
        crop = (box.x0, page_h - box.bottom, page_w - box.x1, box.top)
        bmp = pg.render(scale=dpi / 72, crop=crop)
        bmp.to_pil().save(out_png)
    finally:
        doc.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--pages", type=int, nargs="*", help="1-based page numbers")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--pad", type=float, default=6, help="padding in points")
    ap.add_argument("--min-score", type=float, default=0.35)
    ap.add_argument("--all", action="store_true",
                    help="render every candidate, not just the best per page")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    report = []
    with pdfplumber.open(args.pdf) as pdf:
        pages = args.pages or range(1, len(pdf.pages) + 1)
        for pno in pages:
            page = pdf.pages[pno - 1]
            if page.rotation:
                print(f"page {pno}: rotated {page.rotation}°, crop may be off")
            cands = [c for c in guess_tables(page, pno) if c.score >= args.min_score]
            if not cands:
                print(f"page {pno}: no table guessed")
                continue
            for i, c in enumerate(cands if args.all else cands[:1]):
                box = c.box.pad(args.pad, float(page.width), float(page.height))
                png = args.out / f"{args.pdf.stem}_p{pno}_t{i + 1}.png"
                render_area(args.pdf, pno, box, float(page.width),
                            float(page.height), args.dpi, png)
                print(f"page {pno}: table {i + 1} score={c.score} "
                      f"signals={c.signals} ~{c.rows}x{c.cols} -> {png}")
                report.append({**asdict(c), "box": asdict(box), "png": str(png)})
    (args.out / f"{args.pdf.stem}_tables.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
