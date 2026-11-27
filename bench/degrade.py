"""Simulated scanner for the scan-mode benchmark.

`TABLEFIND_DEGRADE=<preset>` makes every page render in tablefind.ocr go
through a print-and-scan model before OCR:

    render at the scanner's dpi -> gray paper and gray ink -> optical blur
    -> skew -> sensor noise and dust -> JPEG -> resample to the OCR dpi

The image keeps its size and page frame, so answer-key boxes still apply
(a skew of 1 degree moves a table corner by about 3 points). The page is
scanned once at the scanner's dpi; every render of it (the whole page, or a
table area at another dpi, as two-stage scan mode asks for) is cut from that
image, and the scan's own resolution is the scanner's dpi.
tablefind.ocr.deskew straightens the page again before OCR.
Each page gets its own seeded random skew sign and noise, so runs repeat.
"""

from __future__ import annotations

import io
import os
import weakref
import zlib

import numpy as np
from PIL import Image, ImageFilter

# dpi: scanner resolution; skew: degrees; blur: Gaussian radius in scanner px;
# noise: std of Gaussian sensor noise (0..255); dust: fraction of speckled px;
# jpeg: quality (0 = none); paper/ink: gray levels; binar: threshold to 1 bit (fax)
PRESETS = {
    "clean":   dict(dpi=200, skew=0.0, blur=0.0, noise=0, dust=0.0, jpeg=0, paper=255, ink=0),
    "good":    dict(dpi=300, skew=0.5, blur=0.7, noise=6, dust=0.0005, jpeg=85, paper=245, ink=25),
    "typical": dict(dpi=200, skew=1.0, blur=0.9, noise=10, dust=0.001, jpeg=70, paper=235, ink=40),
    "poor":    dict(dpi=150, skew=2.0, blur=1.1, noise=16, dust=0.002, jpeg=50, paper=220, ink=60),
    "fax":     dict(dpi=100, skew=1.0, blur=0.6, noise=8, dust=0.002, jpeg=0, paper=255, ink=0, binar=True),
    # one factor at a time (the rest clean)
    "skew2":   dict(dpi=200, skew=2.0, blur=0.0, noise=0, dust=0.0, jpeg=0, paper=255, ink=0),
    "dpi100":  dict(dpi=100, skew=0.0, blur=0.0, noise=0, dust=0.0, jpeg=0, paper=255, ink=0),
    "noise":   dict(dpi=200, skew=0.0, blur=0.0, noise=16, dust=0.002, jpeg=50, paper=220, ink=60),
    "blur":    dict(dpi=200, skew=0.0, blur=1.5, noise=0, dust=0.0, jpeg=0, paper=255, ink=0),
}


def degrade(img: np.ndarray, p: dict, seed: int, out_shape) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = img.astype(np.float32) / 255.0
    a = p["ink"] + a * (p["paper"] - p["ink"])                     # gray paper, gray ink
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if p["blur"]:
        im = im.filter(ImageFilter.GaussianBlur(p["blur"]))
    if p["skew"]:
        ang = p["skew"] * (1 if rng.random() < 0.5 else -1)
        im = im.rotate(ang, resample=Image.BILINEAR, fillcolor=int(p["paper"]))
    a = np.asarray(im, dtype=np.float32)
    if p["noise"]:
        a = a + rng.normal(0, p["noise"], a.shape)
    if p["dust"]:
        m = rng.random(a.shape) < p["dust"]
        a[m] = rng.uniform(0, 120, int(m.sum()))
    a = np.clip(a, 0, 255).astype(np.uint8)
    if p.get("binar"):
        a = np.where(a < 150, 0, 255).astype(np.uint8)
    im = Image.fromarray(a)
    if p["jpeg"]:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=p["jpeg"])
        im = Image.open(io.BytesIO(buf.getvalue())).convert("L")
    H, W = out_shape
    if im.size != (W, H):
        im = im.resize((W, H), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def install_cache(path: str | None = None):
    """Cache RapidOCR's raw output on disk, keyed by the image's bytes
    (default dir: $TABLEFIND_OCR_CACHE). Re-runs then skip OCR, so the steps
    after it (word boxes, rows and columns) can be tuned quickly."""
    import hashlib
    import pickle
    from types import SimpleNamespace
    path = path or os.environ.get("TABLEFIND_OCR_CACHE")
    if not path:
        return
    from tablefind import ocr
    if getattr(ocr._rapidocr, "_cached", False):
        return
    os.makedirs(path, exist_ok=True)
    orig = ocr._rapidocr

    def call(rgb, **kw):
        lim = kw.get("det_limit")   # part of the key only when set, so old entries still match
        h = hashlib.sha1(rgb[..., 0].tobytes() + repr(rgb.shape).encode()
                         + (f"det{lim}".encode() if lim else b"")
                         + (b"norec" if kw.get("use_rec") is False else b"")).hexdigest()
        f = os.path.join(path, h + ".pkl")
        if os.path.exists(f):
            with open(f, "rb") as fh:
                return pickle.load(fh)
        res = orig()(rgb, **kw)
        keep = SimpleNamespace(
            txts=None if res is None else getattr(res, "txts", None),
            boxes=None if res is None else res.boxes,
            word_results=None if res is None else getattr(res, "word_results", None),
            scores=None if res is None else getattr(res, "scores", None))
        with open(f + ".tmp", "wb") as fh:
            pickle.dump(keep, fh)
        os.replace(f + ".tmp", f)
        return keep

    def engine():
        return call

    engine._cached = True
    ocr._rapidocr = engine


CURRENT = [None]   # the preset in use; use() switches it inside one process


def use(name: str | None):
    """Switch the preset the wrapped render applies (None or "clean": none)."""
    CURRENT[0] = None if name in (None, "", "clean") else name


def install(name: str | None = None):
    """Wrap tablefind.ocr.render with the named preset (default: $TABLEFIND_DEGRADE)."""
    install_cache()
    name = name or os.environ.get("TABLEFIND_DEGRADE")
    if not name:
        return
    use(name)
    from tablefind import ocr
    if getattr(ocr.render, "_degraded", False):
        return
    orig = ocr.render
    orig_dpi = ocr.native_dpi if hasattr(ocr, "native_dpi") else None
    page = {}   # the one page scanned last: (doc id, index, preset) -> (image, scale)

    def scan(doc, index):
        """The whole page through the scanner model, at the scanner's dpi.
        Every render of the page (whole, or a table area at any dpi) is cut
        from this one image, as from a real scan."""
        name = CURRENT[0]
        p = PRESETS[name]
        # id() alone is not enough: a closed document's id is reused by the next one
        key = (id(doc), getattr(doc, "_tf_name", ""), index, name)
        if key not in page or page[key][2]() is not doc:
            page.clear()
            full = orig(doc, index, None, p["dpi"])
            seed = zlib.crc32(f"{getattr(doc, '_tf_name', '')}:{index}:{name}".encode())
            page[key] = (degrade(full.img, p, seed, full.img.shape), full.scale, weakref.ref(doc))
        return page[key][:2]

    def render(doc, index, box=None, dpi=ocr.DPI, pad=2.0):
        target = orig(doc, index, box, dpi, pad)            # only for size and frame
        if CURRENT[0] is None:
            return target
        img, s = scan(doc, index)
        H, W = target.img.shape
        x0, y0 = target.x0 * s, target.top * s
        x1, y1 = x0 + W / target.scale * s, y0 + H / target.scale * s
        x1, y1 = min(x1, img.shape[1]), min(y1, img.shape[0])   # rounding at the page edge
        im = Image.fromarray(img)
        if box is None:   # the whole page, exactly as before two-stage scan mode
            im = im.resize((W, H), Image.BILINEAR) if im.size != (W, H) else im
        else:
            im = im.resize((W, H), Image.BILINEAR, box=(x0, y0, x1, y1))
        return ocr.Raster(np.asarray(im, dtype=np.uint8), target.x0, target.top, target.scale)

    def native_dpi(doc, index, box):
        if CURRENT[0] is None:
            return orig_dpi(doc, index, box) if orig_dpi else None
        return float(PRESETS[CURRENT[0]]["dpi"])

    render._degraded = True
    ocr.render = render
    ocr.native_dpi = native_dpi
