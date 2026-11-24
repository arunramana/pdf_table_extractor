"""Read a page's words and drawn line segments, with two interchangeable backends.

* `load_pdfplumber` uses pdfplumber (pdfminer, pure Python). Accurate, slow.
* `load_pdfium` talks to pdfium (C, Apache/BSD licence) through pypdfium2.
  Same output, many times faster, and keeps the plain `pip install` story.

Output is a `PageData` with coordinates in points, origin top-left, measured
from the top-left of the page's CropBox (the visible page). pdfplumber measures
from the MediaBox instead; `crop_shift` converts between the two.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass, field

import pypdfium2 as pdfium
import pypdfium2.raw as pr


@dataclass
class Word:
    x0: float
    top: float
    x1: float
    bottom: float
    text: str
    ocr: bool = False      # read from the rendered image, not the text layer
    base: float | None = None  # OCR only: baseline of the word's line
    asc: float | None = None   # OCR only: line's ink height above the baseline


@dataclass
class PageData:
    width: float
    height: float
    words: list[Word] = field(default_factory=list)
    hsegs: list[tuple[float, float, float, float]] = field(default_factory=list)
    vsegs: list[tuple[float, float, float, float]] = field(default_factory=list)
    n_chars: int = 0
    n_images: int = 0
    rotation: int = 0


MIN_SEG = 5.0      # ignore strokes shorter than this (points)
AXIS_TOL = 1.0     # how far from horizontal/vertical a stroke may be
THICK_RECT = 4.0   # a filled rect thinner than this counts as a rule


# --------------------------------------------------------------------------
# pdfplumber backend
# --------------------------------------------------------------------------
def load_pdfplumber(page) -> PageData:
    """`page` is a pdfplumber Page."""
    pd = PageData(float(page.width), float(page.height),
                  rotation=int(page.rotation or 0))
    for w in page.extract_words(keep_blank_chars=False, use_text_flow=False):
        pd.words.append(Word(w["x0"], w["top"], w["x1"], w["bottom"], w["text"]))
    for e in page.edges:
        b = (e["x0"], e["top"], e["x1"], e["bottom"])
        if e.get("orientation") == "h" and b[2] - b[0] > MIN_SEG:
            pd.hsegs.append(b)
        elif e.get("orientation") == "v" and b[3] - b[1] > MIN_SEG:
            pd.vsegs.append(b)
    pd.n_chars = len(page.chars)
    pd.n_images = len(page.images)
    return pd


# --------------------------------------------------------------------------
# pdfium backend
# --------------------------------------------------------------------------
_SPACE = {" ", "\t", "\r", "\n", "\xa0", "\x00", "￾", "\x02"}


def _words_pdfium(textpage, ph: float, oy: float, ox: float) -> tuple[list[Word], int]:
    raw = textpage.raw
    n = pr.FPDFText_CountChars(raw)
    rect = pr.FS_RECTF()
    l, b = ctypes.c_double(), ctypes.c_double()
    mtx = pr.FS_MATRIX()
    words: list[Word] = []
    cur: list = []  # [x0, top, x1, bottom, chars]

    def flush():
        if cur:
            words.append(Word(cur[0], cur[1], cur[2], cur[3], "".join(cur[4])))
            cur.clear()

    for i in range(n):
        ch = chr(pr.FPDFText_GetUnicode(raw, i) or 32)
        if ch in _SPACE or pr.FPDFText_IsGenerated(raw, i) == 1:
            flush()
            continue
        # The loose box spans the glyph's advance width and the font's full
        # height, so neighbouring letters (and punctuation) touch.
        if not pr.FPDFText_GetLooseCharBox(raw, i, rect):
            continue
        x0, x1 = rect.left - ox, rect.right - ox
        # ...but its height is the font's full ascent-to-descent, which makes
        # tightly spaced lines overlap. Like pdfminer, make each glyph exactly
        # one font-size tall, sitting on its baseline.
        top, bot = ph - (rect.top - oy), ph - (rect.bottom - oy)
        size = pr.FPDFText_GetFontSize(raw, i)
        if size > 0 and pr.FPDFText_GetMatrix(raw, i, mtx):
            size *= abs(mtx.a * mtx.d - mtx.b * mtx.c) ** 0.5
        if size > 0 and pr.FPDFText_GetCharOrigin(raw, i, l, b):
            if size < 2 * (rect.top - rect.bottom) + 1:  # ignore odd scaling
                base = ph - (b.value - oy)
                bot = base + 0.2 * size
                top = bot - size
        if x1 - x0 <= 0 and bot - top <= 0:
            continue
        if cur:
            h = max(cur[3] - cur[1], bot - top, 1.0)
            same_line = min(cur[3], bot) - max(cur[1], top) > 0.3 * h
            gap = x0 - cur[2]
            if same_line and -0.5 * h < gap < 0.15 * h:
                cur[0], cur[1] = min(cur[0], x0), min(cur[1], top)
                cur[2], cur[3] = max(cur[2], x1), max(cur[3], bot)
                cur[4].append(ch)
                continue
            flush()
        cur.extend([x0, top, x1, bot, [ch]])
    flush()
    return words, n


def _mul(m1, m2):
    """Affine matrices as (a,b,c,d,e,f); returns m1 then m2."""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (a1 * a2 + b1 * c2, a1 * b2 + b1 * d2,
            c1 * a2 + d1 * c2, c1 * b2 + d1 * d2,
            e1 * a2 + f1 * c2 + e2, e1 * b2 + f1 * d2 + f2)


def _get_matrix(obj) -> tuple:
    m = pr.FS_MATRIX()
    if not pr.FPDFPageObj_GetMatrix(obj, m):
        return (1, 0, 0, 1, 0, 0)
    return (m.a, m.b, m.c, m.d, m.e, m.f)


def _walk(obj_iter, parent_m, out_paths, counts, depth=0):
    for obj in obj_iter:
        typ = pr.FPDFPageObj_GetType(obj)
        if typ == pr.FPDF_PAGEOBJ_PATH:
            out_paths.append((obj, _mul(_get_matrix(obj), parent_m)))
        elif typ == pr.FPDF_PAGEOBJ_IMAGE:
            counts["img"] += 1
        elif typ == pr.FPDF_PAGEOBJ_FORM and depth < 8:
            m = _mul(_get_matrix(obj), parent_m)
            k = pr.FPDFFormObj_CountObjects(obj)
            _walk((pr.FPDFFormObj_GetObject(obj, j) for j in range(k)),
                  m, out_paths, counts, depth + 1)


def _segments_pdfium(page, ph: float, oy: float, ox: float):
    raw = page.raw
    paths: list = []
    counts = {"img": 0}
    k = pr.FPDFPage_CountObjects(raw)
    _walk((pr.FPDFPage_GetObject(raw, j) for j in range(k)),
          (1, 0, 0, 1, 0, 0), paths, counts)

    hs, vs = [], []
    fx, fy = ctypes.c_float(), ctypes.c_float()

    def add(p, q):
        (x0, y0), (x1, y1) = p, q
        # to top-left coordinates
        X0, X1 = x0 - ox, x1 - ox
        Y0, Y1 = ph - (y0 - oy), ph - (y1 - oy)
        if abs(Y0 - Y1) <= AXIS_TOL and abs(X1 - X0) > MIN_SEG:
            y = (Y0 + Y1) / 2
            hs.append((min(X0, X1), y, max(X0, X1), y))
        elif abs(X0 - X1) <= AXIS_TOL and abs(Y1 - Y0) > MIN_SEG:
            x = (X0 + X1) / 2
            vs.append((x, min(Y0, Y1), x, max(Y0, Y1)))

    for obj, (a, b, c, d, e, f) in paths:
        n = pr.FPDFPath_CountSegments(obj)
        if n <= 0:
            continue
        start = prev = None
        pts_in_path = []
        for s in range(n):
            seg = pr.FPDFPath_GetPathSegment(obj, s)
            if not pr.FPDFPathSegment_GetPoint(seg, fx, fy):
                continue
            x, y = fx.value, fy.value
            pt = (a * x + c * y + e, b * x + d * y + f)
            typ = pr.FPDFPathSegment_GetType(seg)
            if typ == pr.FPDF_SEGMENT_MOVETO:
                start = prev = pt
            else:
                if prev is not None and typ == pr.FPDF_SEGMENT_LINETO:
                    add(prev, pt)
                prev = pt
                if pr.FPDFPathSegment_GetClose(seg) and start is not None:
                    add(pt, start)
                    prev = start
            pts_in_path.append(pt)
        # A thin filled rectangle is drawn as a closed 4-point path; its long
        # edges were added above. Collapse it to a single centre rule so it
        # matches pdfplumber's behaviour reasonably well.
        if len(pts_in_path) in (4, 5):
            xs = [p[0] for p in pts_in_path]
            ys = [p[1] for p in pts_in_path]
            w, h = max(xs) - min(xs), max(ys) - min(ys)
            if 0 < h < THICK_RECT and w > MIN_SEG:
                y = ph - ((max(ys) + min(ys)) / 2 - oy)
                hs.append((min(xs) - ox, y, max(xs) - ox, y))
            elif 0 < w < THICK_RECT and h > MIN_SEG:
                x = (max(xs) + min(xs)) / 2 - ox
                vs.append((x, ph - (max(ys) - oy), x, ph - (min(ys) - oy)))
    return hs, vs, counts["img"]


def load_pdfium(pdf: pdfium.PdfDocument, index: int) -> PageData:
    """`index` is 0-based."""
    page = pdf[index]
    try:
        # Coordinates are measured from the top-left of the CropBox: the part
        # of the page a viewer shows (and what the benchmarks annotate).
        x0, y0, x1, y1 = visible_box(page)
        pw, ph = x1 - x0, y1 - y0
        rot = page.get_rotation()
        pd = PageData(pw, ph, rotation=rot)
        tp = page.get_textpage()
        try:
            pd.words, pd.n_chars = _words_pdfium(tp, ph, y0, x0)
        finally:
            tp.close()
        pd.hsegs, pd.vsegs, pd.n_images = _segments_pdfium(page, ph, y0, x0)
        return pd
    finally:
        page.close()


def visible_box(page) -> tuple[float, float, float, float]:
    """The CropBox clipped to the MediaBox, as the PDF spec defines the
    visible page (some files have a CropBox larger than the MediaBox)."""
    mx0, my0, mx1, my1 = page.get_mediabox()
    cx0, cy0, cx1, cy1 = page.get_cropbox()
    x0, y0, x1, y1 = max(mx0, cx0), max(my0, cy0), min(mx1, cx1), min(my1, cy1)
    if x1 <= x0 or y1 <= y0:
        return mx0, my0, mx1, my1
    return x0, y0, x1, y1


def crop_shift(pdf: pdfium.PdfDocument, index: int) -> tuple[float, float]:
    """(dx, dy) to add to MediaBox-top-left coordinates (pdfplumber's) to get
    CropBox-top-left coordinates (ours)."""
    page = pdf[index]
    try:
        mx0, my0, mx1, my1 = page.get_mediabox()
        cx0, cy0, cx1, cy1 = visible_box(page)
    finally:
        page.close()
    return (mx0 - cx0, cy1 - my1)
