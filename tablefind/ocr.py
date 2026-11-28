"""Read words and drawn rules from pixels instead of the PDF's text layer.

Used for

* scanned pages (no text layer): the whole page is rendered and read;
* pictures inside a born-digital page (a table pasted as an image): only the
  picture's area is rendered and read, and its words join the page's own;
* `words="image"`: each found table's area is rendered and read, and the
  table is built from those words (for PDFs whose text layer is broken).

Whatever the source, the result is an ordinary `PageData` in points from the
visible page's top-left corner, so table finding and rows-and-columns run
unchanged on it.

Two OCR engines, both optional extras:

* "rapidocr" (default): PP-OCR models run with onnxruntime, which tablefind
  already uses. `pip install tablefind[ocr]`.
* "tesseract": the Tesseract program through pytesseract. Needs Tesseract
  installed on the system.

Drawn rules are found from the pixels directly (long thin runs of dark
pixels), with numpy alone.
"""

from __future__ import annotations

import ctypes
import os
import re
from dataclasses import dataclass

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as pr

from .loader import AXIS_TOL, MIN_BLOCK_WORDS, PageData, Word, load_views, visible_box  # noqa: F401
from .orient import box_to_page, box_to_view, size as turned_size, view_box_to_page

DPI = 200            # render resolution for OCR
INK = 160            # gray level below which a pixel is ink (0 black .. 255 white)
RULE_MIN = 15.0      # a rule is at least this long (points); text strokes are shorter
RULE_THICK = 4.0     # ...and at most this thick (points); thicker is a filled area
MAX_SKEW = 3.0       # deskew: largest tilt looked for (degrees), each way
MIN_SKEW = 0.15      # ...and smallest tilt corrected; straighter pages are left alone
# Noise-robust word boxes (tuned on the dev pages under simulated scans):
SPECK = 3            # ink specks of at most this many pixels (at DPI) are noise
BAND_MIN = 3         # a pixel row (at DPI) is part of a text line with this much ink
BAND_GAP = 0.5       # ...and the line's rows may break for at most this (points)
BASE_DENSE = 0.5     # rows with this share of a line's densest row lie above the baseline
ENGINES = ("rapidocr", "tesseract")
# OCR threads; 0 lets onnxruntime use every core. The benchmark sets 1 per worker.
THREADS = int(os.environ.get("TABLEFIND_OCR_THREADS", "0"))
TESSERACT_CONFIG = "--psm 11"   # sparse text: finds table cells best


# ------------------------------------------------------------------ rendering
@dataclass
class Raster:
    img: np.ndarray       # uint8 gray, H x W
    x0: float             # where the image's top-left sits on the page (points)
    top: float
    scale: float          # pixels per point

    def to_page(self, x0, top, x1, bottom):
        s = self.scale
        return (self.x0 + x0 / s, self.top + top / s, self.x0 + x1 / s, self.top + bottom / s)


def render(doc: pdfium.PdfDocument, index: int, box=None, dpi: int = DPI, pad: float = 2.0) -> Raster:
    """Render page `index` (0-based), or only `box` (x0, top, x1, bottom in
    points from the visible page's top-left), as 8-bit gray.

    The image is in the page's own (unrotated) frame, the frame the text
    layer and `PageData` use, even when the page is shown rotated."""
    page = doc[index]
    try:
        vx0, vy0, vx1, vy1 = visible_box(page)
        pw, ph = vx1 - vx0, vy1 - vy0
        rot = page.get_rotation() % 360
        scale = dpi / 72
        if box is None:
            x0, top, x1, bot = 0.0, 0.0, pw, ph
        else:
            x0, top = max(0.0, box[0] - pad), max(0.0, box[1] - pad)
            x1, bot = min(pw, box[2] + pad), min(ph, box[3] + pad)
        if rot == 0:
            # pdfium's crop is how much to cut from (left, bottom, right, top)
            bmp = page.render(scale=scale, crop=(x0, ph - bot, pw - x1, top), grayscale=True)
            img = _gray(bmp)
        else:
            # undo the page's rotation, then cut out the box
            bmp = page.render(scale=scale, rotation=(360 - rot) % 360, grayscale=True)
            img = _gray(bmp)
            H, W = img.shape
            sy, sx = H / ph, W / pw
            img = img[int(top * sy):int(np.ceil(bot * sy)), int(x0 * sx):int(np.ceil(x1 * sx))]
        return Raster(np.ascontiguousarray(img), x0, top, scale)
    finally:
        page.close()


def _gray(bmp) -> np.ndarray:
    a = bmp.to_numpy()
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2) if a.shape[2] >= 3 else a[..., 0]
    return a.astype(np.uint8)


# --------------------------------------------------------------------- deskew
def estimate_skew(img: np.ndarray, max_deg: float = MAX_SKEW, step: float = 0.1) -> float:
    """The rotation (degrees, counter-clockwise) that makes the text lines of a
    tilted scan horizontal: the angle whose row-ink profile is sharpest
    (largest variance), searched on a 4x smaller image."""
    from PIL import Image
    small = Image.fromarray(img).reduce(4)
    ink = Image.fromarray(((np.asarray(small) < INK) * 255).astype(np.uint8))
    best, best_a = -1.0, 0.0
    for a in np.arange(-max_deg, max_deg + step / 2, step):
        prof = np.asarray(ink.rotate(a, resample=Image.NEAREST), dtype=np.float32).sum(axis=1)
        v = float(prof.var())
        if v > best:
            best, best_a = v, float(a)
    return best_a


def deskew(r: Raster) -> Raster:
    """Straighten a tilted scan before OCR. Rows of a tilted table drift by a
    line height or more across the page, so the rows-and-columns step merges
    them. The image is turned about its centre and keeps its size and page
    frame; pages tilted less than MIN_SKEW are returned unchanged."""
    from PIL import Image
    a = estimate_skew(r.img)
    if abs(a) < MIN_SKEW:
        return r
    fill = int(np.median(r.img[:8]))
    img = Image.fromarray(r.img).rotate(a, resample=Image.BILINEAR, fillcolor=fill)
    return Raster(np.asarray(img, dtype=np.uint8), r.x0, r.top, r.scale)


# ---------------------------------------------------------------------- rules
def _runs_1d(row: np.ndarray, min_len: int):
    """(start, end) of runs of True at least `min_len` long in a 1-D bool array."""
    d = np.diff(np.concatenate(([0], row.view(np.int8), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    keep = ends - starts >= min_len
    return starts[keep], ends[keep]


def _hrules(ink: np.ndarray, min_len: int, max_thick: int, gap: int):
    """Horizontal rules as (x0, y, x1) in pixels: long runs of ink in a pixel
    row, joined across small breaks, stacked rows merged into one rule."""
    found = []  # (y, x0, x1)
    for y in np.flatnonzero(ink.sum(axis=1) >= min_len):
        s, e = _runs_1d(ink[y], 1)
        if not len(s):
            continue
        # join pieces separated by tiny gaps (dashed or anti-aliased rules)
        cs, ce = [s[0]], [e[0]]
        for a, b in zip(s[1:], e[1:]):
            if a - ce[-1] <= gap:
                ce[-1] = b
            else:
                cs.append(a)
                ce.append(b)
        for a, b in zip(cs, ce):
            if b - a >= min_len:
                found.append((int(y), int(a), int(b)))
    # merge runs in consecutive rows that overlap (a rule a few pixels thick)
    groups: list[list] = []  # [y0, y1, x0, x1]
    open_: list[list] = []
    for y, a, b in found:
        nxt = []
        hit = None
        for g in open_:
            if g[1] >= y - 1:
                if hit is None and min(g[3], b) - max(g[2], a) > 0.5 * min(g[3] - g[2], b - a):
                    g[1], g[2], g[3] = y, min(g[2], a), max(g[3], b)
                    hit = g
                nxt.append(g)
        if hit is None:
            g = [y, y, a, b]
            groups.append(g)
            nxt.append(g)
        open_ = nxt
    return [((g[2]), (g[0] + g[1] + 1) / 2, (g[3])) for g in groups if g[1] - g[0] + 1 <= max_thick]


def image_rules(r: Raster):
    """Drawn horizontal and vertical rules in the image, in page points, in
    the same form as `PageData.hsegs` / `vsegs`."""
    ink = r.img < INK
    s = r.scale
    min_len = max(8, int(RULE_MIN * s))
    thick = max(2, int(round(RULE_THICK * s)))
    gap = max(1, int(round(1.0 * s)))
    hs = [r.to_page(a, y, b, y) for a, y, b in _hrules(ink, min_len, thick, gap)]
    vs = [r.to_page(y, a, y, b) for a, y, b in _hrules(ink.T, min_len, thick, gap)]
    return hs, vs


# ---------------------------------------------------------------------- words
_ENGINE_CACHE: dict = {}


def _rapidocr():
    if "rapidocr" not in _ENGINE_CACHE:
        try:
            from rapidocr import RapidOCR
        except ImportError as e:  # pragma: no cover - depends on the install
            raise ImportError("reading words from images needs rapidocr: "
                              "pip install tablefind[ocr]") from e
        import logging
        _ENGINE_CACHE["rapidocr"] = RapidOCR(params={
            "Global.log_level": "error",
            "Global.use_cls": False,          # tables are upright; sideways pages are rotated first
            "Global.max_side_len": 4000,
            "Det.limit_type": "max",
            "Det.limit_side_len": 2560,
            "EngineConfig.onnxruntime.intra_op_num_threads": THREADS or -1,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        })
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    return _ENGINE_CACHE["rapidocr"]


_rapidocr_engine = _rapidocr   # the engine itself, even when a cache wraps _rapidocr


def _split_line(text: str, x0: float, top: float, x1: float, bot: float):
    """Split one text line into words, sharing its width by character count."""
    parts = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if not parts:
        return []
    n = max(1, len(text))
    w = (x1 - x0) / n
    return [(x0 + a * w, top, x0 + b * w, bot, text[a:b]) for a, b in parts]


def _ink_extent(ink: np.ndarray, x0, t, x1, b):
    """Tight (x0, top, x1, bottom) of the ink inside a pixel box, or None."""
    H, W = ink.shape
    X0, T = max(0, int(x0)), max(0, int(t))
    X1, B = min(W, int(np.ceil(x1)) + 1), min(H, int(np.ceil(b)) + 1)
    if X1 <= X0 or B <= T:
        return None
    sub = ink[T:B, X0:X1]
    cols, rows = np.flatnonzero(sub.any(axis=0)), np.flatnonzero(sub.any(axis=1))
    if not len(cols):
        return None
    return X0 + cols[0], T + rows[0], X0 + cols[-1] + 1, T + rows[-1] + 1


def _long_runs(ink: np.ndarray, min_len: int) -> np.ndarray:
    """Mask of pixels in horizontal runs of ink at least `min_len` long."""
    out = np.zeros_like(ink)
    for y in np.flatnonzero(ink.sum(axis=1) >= min_len):
        s, e = _runs_1d(ink[y], min_len)
        for a, b in zip(s, e):
            out[y, a:b] = True
    return out


def _text_ink(ink: np.ndarray, min_len: int) -> np.ndarray:
    """Ink without drawn rules (long horizontal or vertical runs)."""
    return ink & ~_long_runs(ink, min_len) & ~_long_runs(ink.T, min_len).T


def _box_sum(a: np.ndarray, r: int) -> np.ndarray:
    """Sum of `a` over the (2r+1) x (2r+1) window around each pixel."""
    c = np.pad(a.astype(np.int32), ((r + 1, r), (r + 1, r))).cumsum(0).cumsum(1)
    k = 2 * r + 1
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def _despeckle(ink: np.ndarray, scale: float) -> np.ndarray:
    """Ink without isolated specks (scanner noise and dust): pixels with at
    most SPECK ink pixels (scaled to the dpi) in the 5x5 window around them.
    The smallest marks of clean text (a full stop, an i-dot) are larger."""
    n = int(round(SPECK * (scale * 72 / DPI) ** 2))
    if n < 1 or not ink.any():
        return ink
    return ink & (_box_sum(ink, 2) > n)


def _ink_band(ink: np.ndarray, x0, t, x1, b, scale: float):
    """Top and bottom (pixels) of a text line's ink inside its OCR box: the
    rows holding at least BAND_MIN ink pixels, grown from the densest row
    across gaps of at most BAND_GAP points. Stray specks above or below the
    line, and the edge of a neighbouring line caught in a padded box, are
    left out, so neighbouring lines do not touch. None if the box has no ink."""
    H, W = ink.shape
    X0, T = max(0, int(x0)), max(0, int(t))
    X1, B = min(W, int(np.ceil(x1)) + 1), min(H, int(np.ceil(b)) + 1)
    if X1 <= X0 or B <= T:
        return None
    prof = ink[T:B, X0:X1].sum(axis=1)
    if not prof.any():
        return None
    need = max(1, round(BAND_MIN * scale * 72 / DPI))
    on = np.flatnonzero(prof >= min(need, prof.max()))

    gap = max(1, int(round(BAND_GAP * scale)))
    # runs of rows split at more than `gap` empty rows; keep the one with the most ink
    runs = np.split(on, np.flatnonzero(np.diff(on) > gap + 1) + 1)
    best = max(runs, key=lambda r: prof[r[0]:r[-1] + 1].sum())
    return T + best[0], T + best[-1] + 1


def _clip_to_neighbours(boxes):
    """Line boxes cut back to halfway to the next line above and below.
    The text detector pads its boxes, so on tightly set lines a box reaches
    into its neighbours' ascenders and descenders; their ink is not ours."""
    if len(boxes) < 2:
        return boxes
    b = np.asarray(boxes, dtype=float)
    cy, h = (b[:, 1] + b[:, 3]) / 2, b[:, 3] - b[:, 1]
    xo = np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0])
    dc = cy[None, :] - cy[:, None]           # [i, j] > 0: j lies below i
    near = (xo > 0) & (np.abs(dc) > 0.5 * np.minimum(h[:, None], h[None, :]))
    mid = (cy[:, None] + cy[None, :]) / 2
    top = np.where(near & (dc < 0), mid, -np.inf).max(axis=1)
    bot = np.where(near & (dc > 0), mid, np.inf).min(axis=1)
    out = []
    for (x0, t, x1, bt), tp, bm in zip(boxes, top, bot):
        t2, b2 = max(t, tp), min(bt, bm)
        out.append((x0, t2, x1, b2) if b2 - t2 >= 0.4 * (bt - t) else (x0, t, x1, bt))
    return out


def _tight_words(img: np.ndarray, lines, scale: float):
    """OCR boxes are loose (the text detector pads them on every side), which
    hides the gaps between cells. Shrink each word to its ink, and give every
    word on a line the line's ink height, padded like a font box (the PDF
    text layer's words are one font size tall). Scanner specks are ignored,
    so noise does not stretch the boxes until neighbouring lines touch."""
    ink = _despeckle(_text_ink(img < INK, max(8, int(RULE_MIN * scale / 2))), scale)
    out = []
    clipped = _clip_to_neighbours([l for l, _ in lines])
    for (lbox, words), cbox in zip(lines, clipped):
        band = _ink_band(ink, *cbox, scale)
        if band is None:
            continue
        h = band[1] - band[0]
        top, bot = band[0] - 0.15 * h, band[1] + 0.1 * h
        base, asc = _baseline(ink, cbox, band, scale)
        for x0, t, x1, b, text, *cf in words:
            e = _ink_extent(ink, x0 - 1, band[0], x1 + 1, band[1] - 1)
            if e is not None:
                x0, x1 = e[0], e[2]
            out.append((x0, top, x1, bot, text, base, asc, cf[0] if cf else None))
    return out


def _baseline(ink: np.ndarray, box, band, scale: float):
    """(baseline, ink height above it) of a text line, in pixels. Most of a
    line's ink lies between the x-height and the baseline (descenders are
    sparse), so the baseline is the bottom of the dense rows of its ink band:
    rows with at least BASE_DENSE of the band's densest row. Only the band
    counts, so a neighbouring line's ink caught in the box is left out. The ink above
    is followed up from there through any row with ink, even a faint one:
    thin ascenders and capitals can fall below the band's BAND_MIN."""
    H, W = ink.shape
    X0, X1 = max(0, int(box[0])), min(W, int(np.ceil(box[2])) + 1)
    T = max(0, int(box[1]))
    prof = ink[T:band[1], X0:X1].sum(axis=1)
    if X1 <= X0 or not prof.any():
        return float(band[1]), float(band[1] - band[0])
    inb = prof[band[0] - T:]
    inb = inb[inb > 0]
    if not inb.size:
        return float(band[1]), float(band[1] - band[0])
    dense = np.flatnonzero(prof >= BASE_DENSE * inb.max())
    dense = dense[dense >= band[0] - T]
    base, top = dense[-1] + 1, dense[0]
    gap = max(1, int(round(BAND_GAP * scale)))
    k = top - 1
    while k >= 0:
        if prof[k] > 0:
            top, k = k, k - 1
        elif k - gap >= 0 and prof[max(0, k - gap):k].any():
            k -= 1
        else:
            break
    return float(T + base), float(base - top)


def _ocr(img: np.ndarray):
    """RapidOCR's raw result for a gray image."""
    return _rapidocr()(np.repeat(img[..., None], 3, axis=2), return_word_box=True)


def _words_rapidocr(img: np.ndarray, scale: float, res=None):
    if res is None:
        res = _ocr(img)
    if res is None or res.txts is None:
        return []
    lines = []
    wres = getattr(res, "word_results", None) or [None] * len(res.txts)
    scores = getattr(res, "scores", None) or [None] * len(res.txts)
    for txt, box, words, lconf in zip(res.txts, res.boxes, wres, scores):
        lconf = None if lconf is None else float(lconf)
        box = np.asarray(box)
        lbox = (box[:, 0].min(), box[:, 1].min(), box[:, 0].max(), box[:, 1].max())
        ws = []
        if not words:
            ws = [w + (lconf,) for w in _split_line(txt, *lbox)]
        else:  # word_results splits Latin text at spaces
            for wt, wc, wb in words:
                wb = np.asarray(wb)
                if wt.strip():
                    ws += [w + (float(wc),) for w in
                           _split_line(wt.strip(), wb[:, 0].min(), lbox[1], wb[:, 0].max(), lbox[3])]
        lines.append((lbox, ws))
    return _tight_words(img, lines, scale)


def _words_tesseract(img: np.ndarray, scale: float):
    try:
        import pytesseract
    except ImportError as e:  # pragma: no cover
        raise ImportError("engine='tesseract' needs pytesseract and the Tesseract program") from e
    d = pytesseract.image_to_data(img, config=TESSERACT_CONFIG,
                                  output_type=pytesseract.Output.DICT)
    out = []
    for t, x, y, w, h, c in zip(d["text"], d["left"], d["top"], d["width"], d["height"], d["conf"]):
        t = (t or "").strip()
        if t and float(c) >= 0:
            out.append((x, y, x + w, y + h, t))
    return out


def image_words(r: Raster, engine: str = "rapidocr", res=None) -> list[Word]:
    """OCR words of the image, in page points. `res`: RapidOCR's result for
    `r.img`, when already at hand."""
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, not {engine!r}")
    if r.img.size == 0 or r.img.shape[0] < 8 or r.img.shape[1] < 8:
        return []
    if engine == "rapidocr":
        raw = _words_rapidocr(r.img, r.scale, res)
    else:
        raw = _words_tesseract(r.img, r.scale)
    words = []
    for x0, t, x1, b, text, *bl in raw:
        X0, T, X1, B = r.to_page(float(x0), float(t), float(x1), float(b))
        base = asc = conf = None
        if bl:  # baseline and ink height above it, confidence (rapidocr)
            base, asc = r.top + bl[0] / r.scale, bl[1] / r.scale
            conf = bl[2] if len(bl) > 2 else None
        words.append(Word(X0, T, X1, B, text, True, base, asc, conf=conf))
    words.sort(key=lambda w: (round(w.top), w.x0))
    return words


def read_raster(r: Raster, engine: str = "rapidocr", res=None):
    """(words, hsegs, vsegs) read from an image."""
    hs, vs = image_rules(r)
    return image_words(r, engine, res), hs, vs


# ---------------------------------------------------------- text direction
# TABLEFIND_TURNS=0 reads every image as it is (no sideways or upside-down text).
TURNS = os.environ.get("TABLEFIND_TURNS", "1") != "0"
# A page (or area) is read turned when at least TURN_LINES of its text lines
# run up or down (OCR's line boxes TALL times taller than wide) and they are
# at least twice as many as the lines that run across (TALL times wider than
# tall). A group of at least GROUP_LINES sideways lines on an otherwise
# upright page, again twice as many as the lines across inside it, that the
# recogniser reads more surely turned, is read on its own; it is a sideways
# table when that gives at least MIN_BLOCK_WORDS words (loader.py), else it
# is left as it was read (turned column headings, an axis label).
TURN_LINES = 6
GROUP_LINES = 12
TALL = 1.5
# Which way up: text is read turned when the recogniser is surer of the
# largest REC_LINES lines read that way, by at least SURER (mean confidence).
# The cheaper text-direction classifier screens pages first: a page is only
# checked for being upside down when at least FLIP_SHARE of its votes
# (confidence-weighted, over the largest CLS_LINES lines) say so.
REC_LINES = 12
SURER = 0.1
FLIP_SHARE = 0.25
CLS_LINES = 20
GROUP_PAD = 10.0     # margin (points) around a sideways group when it is read


def _cls_model():
    """RapidOCR's text-direction classifier (upright or upside down)."""
    if "cls" not in _ENGINE_CACHE:
        _ENGINE_CACHE["cls"] = _rapidocr_engine()._load_cls_model()
    return _ENGINE_CACHE["cls"]


def _line_boxes(res) -> np.ndarray:
    if res is None or getattr(res, "boxes", None) is None or not len(res.boxes):
        return np.zeros((0, 4))
    return np.array([[b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()]
                     for b in map(np.asarray, res.boxes)], dtype=float)


def _cls_votes(img: np.ndarray, boxes, k: int = 0) -> tuple[float, float]:
    """(upright, upside down) votes of the text-direction classifier over
    the line crops `boxes` of `img`, each turned by k quarter turns first;
    each vote weighs its confidence."""
    H, W = img.shape
    crops = []
    for x0, t, x1, b in boxes:
        c = img[max(0, int(t)):min(H, int(np.ceil(b))), max(0, int(x0)):min(W, int(np.ceil(x1)))]
        if c.shape[0] >= 4 and c.shape[1] >= 4:
            crops.append(np.ascontiguousarray(np.repeat(np.rot90(c, k)[..., None], 3, axis=2)))
    if not crops:
        return 0.0, 0.0
    up = down = 0.0
    for lab, sc in _cls_model()(crops).cls_res:
        if str(lab) == "180":
            down += float(sc)
        else:
            up += float(sc)
    return up, down


def _largest(boxes, n: int = CLS_LINES):
    a = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return boxes[np.argsort(-a)[:n]]


def _rec_conf(img: np.ndarray, boxes, k: int = 0) -> float:
    """Mean confidence of the recogniser reading the largest REC_LINES line
    crops `boxes` of `img`, each turned by k quarter turns first."""
    from rapidocr.ch_ppocr_rec import TextRecInput
    if "rec" not in _ENGINE_CACHE:
        _ENGINE_CACHE["rec"] = _rapidocr_engine()._load_rec_model()
    H, W = img.shape
    crops = []
    for x0, t, x1, b in _largest(boxes, REC_LINES):
        c = img[max(0, int(t)):min(H, int(np.ceil(b))), max(0, int(x0)):min(W, int(np.ceil(x1)))]
        if c.shape[0] >= 4 and c.shape[1] >= 4:
            crops.append(np.ascontiguousarray(np.repeat(np.rot90(c, k)[..., None], 3, axis=2)))
    if not crops:
        return 0.0
    return float(np.mean([float(s) for s in _ENGINE_CACHE["rec"](TextRecInput(img=crops)).scores]))


def _sideways_turn(img: np.ndarray, boxes, check: bool = False) -> int:
    """1 or 3: the quarter turns that make sideways lines `boxes` upright,
    whichever the recogniser reads with more confidence. With `check`, 0
    when it reads them as they are (upright) more surely than either."""
    c1, c3 = _rec_conf(img, boxes, 1), _rec_conf(img, boxes, 3)
    k, c = (1, c1) if c1 >= c3 else (3, c3)
    if check and c < _rec_conf(img, boxes, 0) + SURER:
        return 0
    return k


def _groups(boxes, gap: float):
    """Boxes that lie within `gap` of each other, joined into groups; returns
    a list of index arrays."""
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            if a[0] - gap <= b[2] and b[0] - gap <= a[2] and a[1] - gap <= b[3] and b[1] - gap <= a[3]:
                parent[find(i)] = find(j)
    out: dict = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return [np.array(v) for v in out.values()]


def text_turn(img: np.ndarray, res):
    """Which way the text of `img` runs, from OCR's line boxes `res`:
    (k, groups). k is the quarter turns that make most of the text upright
    (0 when it already is). On an upright image, `groups` are the groups of
    sideways lines, as (pixel box (x0, top, x1, bottom), their own k)."""
    boxes = _line_boxes(res)
    if not len(boxes):
        return 0, []
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    tall, wide = h >= TALL * w, w >= TALL * h
    if tall.sum() >= TURN_LINES and tall.sum() >= 2 * wide.sum():
        return _sideways_turn(img, boxes[tall]), []
    if wide.sum() >= TURN_LINES:
        up, down = _cls_votes(img, _largest(boxes[wide]))
        if down >= FLIP_SHARE * (up + down) and \
                _rec_conf(img, boxes[wide], 2) >= _rec_conf(img, boxes[wide], 0) + SURER:
            return 2, []     # sideways groups, if any, are found on the turned image
    groups = []
    if tall.sum() >= TURN_LINES:
        tb = boxes[tall]
        gap = 2.0 * float(np.median(tb[:, 2] - tb[:, 0]))
        cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        for idx in _groups(tb, gap):
            if len(idx) < GROUP_LINES:
                continue
            g = tb[idx]
            gb = (g[:, 0].min(), g[:, 1].min(), g[:, 2].max(), g[:, 3].max())
            across = wide & (cx >= gb[0]) & (cx <= gb[2]) & (cy >= gb[1]) & (cy <= gb[3])
            if len(idx) >= 2 * across.sum():
                kg = _sideways_turn(img, g, check=True)
                if kg:
                    groups.append((gb, kg))
    return 0, groups


def turned(r: Raster, k: int, W: float, H: float) -> Raster:
    """`r` (part of a W x H page) turned by k quarter turns, placed in the
    view of the page turned the same way (orient.py)."""
    if k % 4 == 0:
        return r
    h, w = r.img.shape
    box = (r.x0, r.top, r.x0 + w / r.scale, r.top + h / r.scale)
    tb = box_to_view(box, k, W, H)
    return Raster(np.ascontiguousarray(np.rot90(r.img, k)), tb[0], tb[1], r.scale)


def read_area(r: Raster, W: float, H: float, engine: str = "rapidocr",
              straighten: bool = True):
    """Read an image of (part of) a W x H page in whichever direction its
    text runs. Returns [(k, words, hsegs, vsegs)]: first the area's text,
    then one entry for each sideways table on it, each in the view turned by
    its k. `straighten` corrects a scan's small tilt (`deskew`)."""
    r0 = deskew(r) if straighten else r
    if engine != "rapidocr" or not TURNS:
        return [(0, *read_raster(r0, engine))]
    res = _ocr(r0.img)
    k, groups = text_turn(r0.img, res)
    if k:   # read again, turned upright (and straightened in that direction)
        rt = turned(r, k, W, H)
        out = [(k, *read_raster(deskew(rt) if straighten else rt, engine))]
    else:
        out = [(0, *read_raster(r0, engine, res))]
    pad = int(round(GROUP_PAD * r0.scale))
    hh, ww = r0.img.shape
    for (x0, t, x1, b), kg in groups:
        X0, T = max(0, int(x0) - pad), max(0, int(t) - pad)
        X1, B = min(ww, int(np.ceil(x1)) + pad), min(hh, int(np.ceil(b)) + pad)
        sub = Raster(np.ascontiguousarray(r0.img[T:B, X0:X1]), r0.x0 + X0 / r0.scale,
                     r0.top + T / r0.scale, r0.scale)
        words, hs, vs = read_raster(turned(sub, kg, W, H), engine)
        if len(words) < MIN_BLOCK_WORDS:
            continue
        for w in words:
            w.turn = kg
        # the group is read in its own view; on the upright page its words were misread
        area = sub.to_page(0, 0, X1 - X0, B - T)
        out[0] = (0, [w for w in out[0][1] if not _inside(w, area, 0.0)], out[0][2], out[0][3])
        out.append((kg, words, hs, vs))
    for w in out[0][1]:
        if not w.turn:
            w.turn = out[0][0]
    return out


# ------------------------------------------------------------- page building
def _page_info(doc: pdfium.PdfDocument, index: int):
    page = doc[index]
    try:
        x0, y0, x1, y1 = visible_box(page)
        return x1 - x0, y1 - y0, page.get_rotation()
    finally:
        page.close()


def _add_read(views: list, reads, W: float, H: float, rot: int, n_images: int):
    """Put what `read_area` returned into the view for its direction, making
    the view when there is none yet."""
    for k, words, hs, vs in reads:
        v = next((v for v in views if v.turn == k), None)
        if v is None:
            v = PageData(*turned_size(k, W, H), n_images=n_images, rotation=rot, turn=k)
            views.append(v)
        v.words.extend(words)
        v.hsegs.extend(hs)
        v.vsegs.extend(vs)
        v.n_chars += sum(len(w.text) for w in words)


def _main_first(views: list) -> list:
    """Views with words (or the first view, if none has any), the one with
    the most words first."""
    keep = [v for v in views if v.words] or views[:1]
    return sorted(keep, key=lambda v: -len(v.words))


def scan_views(doc: pdfium.PdfDocument, index: int, box=None, dpi: int = DPI,
               engine: str = "rapidocr") -> list[PageData]:
    """The rendered page (or only `box`) read with OCR, ignoring the text
    layer and the drawing commands: one `PageData` for each direction the
    text runs in (orient.py), the main one first."""
    W, H, rot = _page_info(doc, index)
    views: list = []
    _add_read(views, read_area(render(doc, index, box, dpi), W, H, engine), W, H, rot, 1)
    for v in views:
        v.words.sort(key=lambda w: (round(w.top), w.x0))
    return _main_first(views)


# -------------------------------------------------- scan mode: find, then read
# TABLEFIND_SCAN=page reads the whole page with OCR (the old scan mode);
# "detect" (default) finds the tables from pixels first and reads only them.
SCAN = os.environ.get("TABLEFIND_SCAN", "detect")
DET_PAD = float(os.environ.get("TABLEFIND_DET_PAD", "24"))      # margin round a found table (points)
DET_PAD_REL = float(os.environ.get("TABLEFIND_DET_PAD_REL", "0.05"))  # ...plus this share of its size


def merge_boxes(boxes):
    """Boxes that overlap merged into their union, until none overlap."""
    regs = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out: list[list] = []
        for b in regs:
            for o in out:
                if b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3]:
                    o[:] = [min(o[0], b[0]), min(o[1], b[1]), max(o[2], b[2]), max(o[3], b[3])]
                    changed = True
                    break
            else:
                out.append(b)
        regs = out
    return [tuple(r) for r in regs]


def table_regions(found, W: float, H: float, pad: float = DET_PAD, rel: float = DET_PAD_REL):
    """The areas to read for the detector's boxes: each box grown by `pad`
    points plus `rel` of its size, kept on the page, overlapping ones merged."""
    out = []
    for (x0, t, x1, b), _ in found:
        px, py = pad + rel * (x1 - x0), pad + rel * (b - t)
        out.append((max(0.0, x0 - px), max(0.0, t - py), min(W, x1 + px), min(H, b + py)))
    return merge_boxes(out)


def detect_views(doc: pdfium.PdfDocument, index: int, dpi: int = DPI,
                 engine: str = "rapidocr") -> list[PageData]:
    """Scan mode in two stages. Stage 1: the pixel detector (detect.py) boxes
    the tables on a small render of the page, with no OCR. Stage 2: each box,
    padded, is rendered at `dpi`, straightened, turned upright if its text
    runs sideways or upside down, and read (`read_area`). Only those areas
    have words, so the table finder then places each table's edges from them.
    The detector's boxes are kept on the main view as `det` (page frame)."""
    from .detect import detector
    W, H, rot = _page_info(doc, index)
    found = detector().page_boxes(doc, index)
    views: list = []
    for reg in table_regions(found, W, H):
        r = render(doc, index, reg, dpi, pad=0.0)
        _add_read(views, read_area(r, W, H, engine), W, H, rot, 1)
    if not views:
        views = [PageData(W, H, n_images=1, rotation=rot)]
    for v in views:
        v.words.sort(key=lambda w: (round(w.top), w.x0))
    views = _main_first(views)
    views[0].det = found
    return views


def page_from_image(doc: pdfium.PdfDocument, index: int, box=None, dpi: int = DPI,
                    engine: str = "rapidocr") -> PageData:
    """A `PageData` read from the rendered page (or only `box`), ignoring the
    text layer and the drawing commands (the main view of `scan_views`)."""
    return scan_views(doc, index, box, dpi, engine)[0]


def picture_boxes(doc: pdfium.PdfDocument, index: int, min_area: float = 0.02):
    """Boxes (points, visible page top-left) of the image objects on a page
    covering at least `min_area` of it."""
    page = doc[index]
    try:
        vx0, vy0, vx1, vy1 = visible_box(page)
        pw, ph = vx1 - vx0, vy1 - vy0
        out = []
        L, B, R, T = (ctypes.c_float() for _ in range(4))

        def walk(objs, depth=0):
            for obj in objs:
                typ = pr.FPDFPageObj_GetType(obj)
                if typ == pr.FPDF_PAGEOBJ_IMAGE:
                    if pr.FPDFPageObj_GetBounds(obj, L, B, R, T):
                        out.append((L.value, B.value, R.value, T.value))
                elif typ == pr.FPDF_PAGEOBJ_FORM and depth < 8:
                    k = pr.FPDFFormObj_CountObjects(obj)
                    walk((pr.FPDFFormObj_GetObject(obj, j) for j in range(k)), depth + 1)

        raw = page.raw
        walk(pr.FPDFPage_GetObject(raw, j) for j in range(pr.FPDFPage_CountObjects(raw)))
    finally:
        page.close()
    boxes = []
    for l, b, r_, t in out:
        x0, x1 = max(0.0, l - vx0), min(pw, r_ - vx0)
        top, bot = max(0.0, ph - (t - vy0)), min(ph, ph - (b - vy0))
        if x1 > x0 and bot > top and (x1 - x0) * (bot - top) >= min_area * pw * ph:
            boxes.append((x0, top, x1, bot))
    return boxes


def _inside(w: Word, box, pad: float = 1.0) -> bool:
    cx, cy = (w.x0 + w.x1) / 2, (w.top + w.bottom) / 2
    return box[0] - pad <= cx <= box[2] + pad and box[1] - pad <= cy <= box[3] + pad


def _looks_like_text(r: Raster) -> bool:
    """Cheap check before OCR: a picture of a table or text is mostly light
    background with a little dark ink; photos and maps are not."""
    a = r.img
    if a.size == 0:
        return False
    light = (a > 200).mean()
    ink = (a < INK).mean()
    return light > 0.6 and 0.003 < ink < 0.3


def is_scanned(pd: PageData) -> bool:
    """A page with (almost) no text layer that shows pictures: a scan, read
    from pixels as a whole (`needs_image` returns the whole page for it)."""
    return pd.n_images > 0 and len(pd.words) < 5


def needs_image(pd: PageData, doc: pdfium.PdfDocument, index: int):
    """Areas of the page whose words must come from pixels: the whole page
    when it has (almost) no text layer but shows pictures, else pictures that
    carry no text of their own. Returns a list of boxes; [] means none."""
    if pd.n_images == 0:
        return []
    W, H = turned_size(pd.turn, pd.width, pd.height)
    if is_scanned(pd):
        return [(0.0, 0.0, W, H)]
    words = pd.words
    if pd.turn:   # pictures are found on the page, not in the view
        words = [Word(*view_box_to_page(pd, (w.x0, w.top, w.x1, w.bottom)), w.text) for w in words]
    out = []
    for b in picture_boxes(doc, index):
        if not any(_inside(w, b) for w in words):
            out.append(b)
    # a picture covering nearly the whole page under a thin text layer (an
    # OCR'd scan whose text is kept) is left alone: it already has words
    return out


def add_image_views(views: list, doc: pdfium.PdfDocument, index: int, boxes,
                    dpi: int = DPI, engine: str = "rapidocr") -> list[PageData]:
    """Read each box (on the page) from pixels and add its words and rules to
    the view for the direction its text runs in. Returns the views, main
    one first."""
    W, H, rot = _page_info(doc, index)
    n_images = views[0].n_images if views else 1
    touched = False
    for b in boxes:
        if not _looks_like_text(render(doc, index, b, 50, pad=0.0)):
            continue
        r = render(doc, index, b, dpi, pad=0.0)
        # a scanned page (not a picture placed on a page) is straightened
        big = len(boxes) == 1 and (b[2] - b[0]) * (b[3] - b[1]) > 0.8 * W * H
        _add_read(views, read_area(r, W, H, engine, straighten=big), W, H, rot, n_images)
        touched = True
    if touched:
        for v in views:
            v.words.sort(key=lambda w: (round(w.top), w.x0))
        return _main_first(views)
    return views


def add_image_words(pd: PageData, doc: pdfium.PdfDocument, index: int, boxes,
                    dpi: int = DPI, engine: str = "rapidocr") -> PageData:
    """Read each box from pixels and add its words and rules to `pd` (text
    in other directions is left out; see `add_image_views`)."""
    add_image_views([pd], doc, index, boxes, dpi, engine)
    return pd


def table_pages(doc: pdfium.PdfDocument, index: int, pd: PageData, boxes, dpi: int = DPI,
                engine: str = "rapidocr", pad: float = 4.0) -> list[PageData]:
    """For each box, a copy of `pd` whose words and rules inside the box come
    from the rendered page instead of the PDF. The area covering all boxes
    is rendered and read once."""
    boxes = [tuple(b) for b in boxes]
    if not boxes:
        return []
    union = (min(b[0] for b in boxes), min(b[1] for b in boxes),
             max(b[2] for b in boxes), max(b[3] for b in boxes))
    if pd.turn:   # render on the page, then turn into the view
        W, H = turned_size(pd.turn, pd.width, pd.height)
        r = turned(render(doc, index, box_to_page(union, pd.turn, W, H), dpi, pad=pad), pd.turn, W, H)
    else:
        r = render(doc, index, union, dpi, pad=pad)
    words, hs, vs = read_raster(r, engine)
    out = []
    for b in boxes:
        area = (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)

        def seg_in(s, area=area):
            return area[0] <= (s[0] + s[2]) / 2 <= area[2] and area[1] <= (s[1] + s[3]) / 2 <= area[3]

        out.append(PageData(
            pd.width, pd.height,
            words=[w for w in pd.words if not _inside(w, area, 0.0)]
            + [w for w in words if _inside(w, area, 0.0)],
            hsegs=[s for s in pd.hsegs if not seg_in(s)] + [s for s in hs if seg_in(s)],
            vsegs=[s for s in pd.vsegs if not seg_in(s)] + [s for s in vs if seg_in(s)],
            n_chars=pd.n_chars, n_images=pd.n_images, rotation=pd.rotation, turn=pd.turn))
    return out


def table_page(doc: pdfium.PdfDocument, index: int, pd: PageData, box, dpi: int = DPI,
               engine: str = "rapidocr", pad: float = 4.0) -> PageData:
    """A copy of `pd` whose words and rules inside `box` come from the
    rendered table area instead of the PDF."""
    return table_pages(doc, index, pd, [box], dpi, engine, pad)[0]


# ------------------------------------------------------------------ one entry
WORDS = ("pdf", "auto", "image", "scan")


def read_views(doc: pdfium.PdfDocument, index: int, words: str = "auto",
               engine: str = "rapidocr", dpi: int = DPI) -> list[PageData]:
    """Load page `index` (0-based) for table finding: one `PageData` for each
    direction its text runs in (orient.py), the main one first. Most pages
    have one.

    words="pdf"   the text layer only (no OCR);
    words="auto"  the text layer, plus OCR of pictures that carry no text;
                  a page with no text layer (a scan) is read as words="scan"
                  does: tables found from pixels, then only they are read
                  (TABLEFIND_SCAN=page reads the whole page instead);
    words="image" as "auto"; the caller also rebuilds each table from its
                  rendered area (`table_pages`);
    words="scan"  ignore the text layer and the drawing commands and read
                  the whole rendered page, as if it were scanned.
    """
    if words not in WORDS:
        raise ValueError(f"words must be one of {WORDS}, not {words!r}")
    if words == "scan":
        if SCAN == "detect":
            return detect_views(doc, index, dpi, engine)
        return scan_views(doc, index, None, dpi, engine)
    views = load_views(doc, index)
    if words in ("auto", "image"):
        if SCAN == "detect" and is_scanned(views[0]):
            # a scanned page: find its tables from pixels, read only them
            return detect_views(doc, index, dpi, engine)
        areas = needs_image(views[0], doc, index)
        if areas:
            views = add_image_views(views, doc, index, areas, dpi, engine)
    return views


def read_page(doc: pdfium.PdfDocument, index: int, words: str = "auto",
              engine: str = "rapidocr", dpi: int = DPI) -> PageData:
    """The main view of `read_views`."""
    return read_views(doc, index, words, engine, dpi)[0]
