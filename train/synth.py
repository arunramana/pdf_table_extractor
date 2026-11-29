"""Made-up tables in the style of French geology and seismic reports (BRGM), as
gray images with Table Transformer objects, for fine-tuning (train/tatr_data.py).

Nothing here comes from the benchmark: the words are a fixed vocabulary of
common report terms, the layouts are drawn at random:
  * 2 to 8 columns: a label column (wrapped text), then text, number, range,
    yes/no and code columns;
  * one or two header rows; with two, a group label spans some columns;
  * labels in the first column that span 2 to 4 rows (a group of criteria);
  * section rows (one cell across the table), empty cells, multi-line cells;
  * full grid, row rules only, header rules only, a box, or no rules; header
    shading; several fonts and sizes.
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = [("arial.ttf", "arialbd.ttf"), ("calibri.ttf", "calibrib.ttf"), ("times.ttf", "timesbd.ttf"),
         ("cambria.ttc", "cambriab.ttf"), ("georgia.ttf", "georgiab.ttf"), ("verdana.ttf", "verdanab.ttf"),
         ("tahoma.ttf", "tahomabd.ttf"), ("ARIALN.TTF", "ARIALNB.TTF")]
FONT_DIR = os.environ.get("WINDIR", r"C:\Windows") + r"\Fonts"

WORDS = ("sol sable argile limon gravier marne calcaire basalte remblai alluvions colluvions altérites "
         "formation volcanoclastique horizon couche niveau substratum nappe profondeur épaisseur "
         "sondage forage essai pénétromètre pressiomètre module pression limite résistance pointe "
         "vitesse onde cisaillement fréquence résonance accélération spectre site station réseau "
         "classe zone sismicité aléa liquéfaction critère exclusion suspicion susceptibilité "
         "échantillon teneur eau indice plasticité densité granulométrie passant tamis diamètre "
         "moyenne médiane écart type valeur minimale maximale mesurée estimée retenue calculée "
         "commune lieu-dit secteur bâtiment ouvrage fondation superficielle profonde radier pieux "
         "nord sud est ouest amont aval rive droite gauche plateau versant talweg remarque observation "
         "the of soil depth layer value site class mean").split()
CODES = ["SPs1", "SPs2", "SPs3", "SPs4", "SC1", "SC2", "PZ1", "PM3", "EC8", "A", "B", "C", "D", "E",
         "B-C", "B-C-E", "RA", "1T", "ED", "QM", "AM", "S1", "S2", "S3", "IIIa", "Ia", "Ib", "n.d.", "-"]
YESNO = [("oui", "non"), ("OUI", "NON"), ("Oui", "Non"), ("yes", "no"), ("X", ""), ("+", "-")]
UNITS = ["m", "m/s", "kPa", "MPa", "%", "Hz", "g", "mm", "µm", "km", "cm"]


def _num(rng):
    k = rng.randint(6)
    if k == 0:
        return str(rng.randint(1, 2000))
    if k == 1:
        return f"{rng.uniform(0, 100):.{rng.randint(1, 3)}f}".replace(".", ",")
    if k == 2:
        return f"{rng.randint(1, 99)} {rng.randint(0, 999):03d}"
    if k == 3:
        return f"{rng.uniform(-20, 50):.{rng.randint(1, 6)}f}".replace(".", ",")
    if k == 4:
        return f"{rng.randint(0, 100)} %"
    return f"{rng.uniform(0, 30):.1f}".replace(".", ",") + " " + UNITS[rng.randint(len(UNITS))]


def _range(rng):
    a = rng.uniform(0, 20)
    return f"{a:.1f} à {a + rng.uniform(0.5, 10):.1f} m".replace(".", ",")


def _phrase(rng, lo, hi):
    n = rng.randint(lo, hi + 1)
    w = [WORDS[rng.randint(len(WORDS))] for _ in range(n)]
    s = " ".join(w)
    return s[:1].upper() + s[1:]


def _cell(kind, rng, yn):
    if kind == "label":
        return _phrase(rng, 1, 9)
    if kind == "text":
        return _phrase(rng, 1, 4)
    if kind == "num":
        return _num(rng)
    if kind == "range":
        return _range(rng)
    if kind == "yesno":
        return yn[rng.randint(2)]
    return CODES[rng.randint(len(CODES))]


def _wrap(draw, text, font, width):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if cur and draw.textlength(t, font=font) > width:
            lines.append(cur)
            cur = w
        else:
            cur = t
    if cur or not lines:
        lines.append(cur)
    return lines


def make(rng):
    """(gray uint8 image, [(label, (x0, y0, x1, y1)) in pixels])."""
    fr, fb = FONTS[rng.randint(len(FONTS))]
    size = int(rng.randint(11, 18))
    try:
        font = ImageFont.truetype(os.path.join(FONT_DIR, fr), size)
        bold = ImageFont.truetype(os.path.join(FONT_DIR, fb), size)
    except OSError:
        font = bold = ImageFont.truetype(os.path.join(FONT_DIR, "arial.ttf"), size)
    hfont = bold if rng.rand() < 0.6 else font
    scratch = ImageDraw.Draw(Image.new("L", (10, 10)))
    lh = int(size * rng.uniform(1.15, 1.45))
    padx, pady = int(rng.randint(3, 10)), int(rng.randint(2, 7))

    C = int(rng.randint(2, 9))
    kinds = ["label"] + [str(k) for k in rng.choice(["text", "num", "num", "range", "yesno", "code"], C - 1)]
    yn = YESNO[rng.randint(len(YESNO))]
    nbody = int(rng.randint(3, 19))
    two_head = C >= 3 and rng.rand() < 0.35
    groups = rng.rand() < 0.3 and nbody >= 4
    sections = rng.rand() < 0.2

    # cells: dict (r, c) -> (text, rowspan, colspan, font, kind)
    cells = {}
    r = 0
    head = []
    if two_head:
        a = int(rng.randint(1, C - 1)); z = int(rng.randint(a + 1, C))   # group label over columns a..z-1
        cells[(0, 0)] = (_phrase(rng, 1, 2), 2, 1, hfont, "head")
        for c in range(1, C):
            if a <= c < z:
                if c == a:
                    cells[(0, c)] = (_phrase(rng, 1, 4), 1, z - a, hfont, "head")
                cells[(1, c)] = (_phrase(rng, 1, 2), 1, 1, hfont, "head")
            else:
                cells[(0, c)] = (_phrase(rng, 1, 3), 2, 1, hfont, "head")
        head = [0, 1]
        r = 2
    else:
        for c in range(C):
            cells[(0, c)] = (_phrase(rng, 1, 3), 1, 1, hfont, "head")
        head = [0]
        r = 1
    sec_rows = []
    left = nbody
    while left > 0:
        if sections and rng.rand() < 0.15:
            cells[(r, 0)] = (_phrase(rng, 1, 5), 1, C, bold, "section")
            sec_rows.append(r)
            r += 1
            left -= 1
            continue
        span = int(rng.randint(2, 5)) if groups and rng.rand() < 0.5 else 1
        span = min(span, left)
        for i in range(span):
            for c in range(C):
                if c == 0 and i > 0:
                    continue
                if rng.rand() < 0.06 and c > 0:
                    continue   # empty cell
                rs = span if c == 0 else 1
                cells[(r + i, c)] = (_cell(kinds[c], rng, yn), rs, 1, font, kinds[c])
        r += span
        left -= span
    R = r

    # column widths
    maxw = {"label": rng.randint(120, 260), "text": rng.randint(70, 160)}
    width = [40] * C
    for (rr, c), (text, rs, cs, f, kind) in cells.items():
        if cs != 1:
            continue
        cap = maxw.get(kinds[c] if kind != "head" else "text", 10 ** 6)
        wbox = min(cap, scratch.textlength(text, font=f))
        width[c] = max(width[c], int(wbox) + 2 * padx)
    # wrap texts and row heights
    lines = {}
    for key, (text, rs, cs, f, kind) in cells.items():
        c = key[1]
        wbox = sum(width[c:c + cs]) - 2 * padx
        lines[key] = _wrap(scratch, text, f, max(10, wbox))
    height = [lh + 2 * pady] * R
    for (rr, c), ls in lines.items():
        rs = cells[(rr, c)][1]
        need = len(ls) * lh + 2 * pady
        if rs == 1:
            height[rr] = max(height[rr], need)
    for (rr, c), ls in lines.items():   # a row span needs room over its rows
        rs = cells[(rr, c)][1]
        need = len(ls) * lh + 2 * pady
        have = sum(height[rr:rr + rs])
        if rs > 1 and need > have:
            height[rr + rs - 1] += need - have

    M = int(rng.randint(12, 30))
    W, H = sum(width) + 2 * M, sum(height) + 2 * M
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    xs = np.cumsum([M] + width).tolist()
    ys = np.cumsum([M] + height).tolist()
    style = rng.choice(["grid", "grid", "rows", "head", "box", "none"])
    lw = int(rng.choice([1, 1, 1, 2]))
    right = [rng.rand() < 0.7 for _ in range(C)]   # number columns: right-aligned or centred, per column
    ink = int(rng.randint(0, 90))
    if rng.rand() < 0.3:   # header shading
        d.rectangle([xs[0], ys[0], xs[-1], ys[len(head)]], fill=int(rng.randint(200, 235)))
    for rr in sec_rows if rng.rand() < 0.5 else []:
        d.rectangle([xs[0], ys[rr], xs[-1], ys[rr + 1]], fill=int(rng.randint(215, 240)))

    def hline(y):
        d.line([xs[0], y, xs[-1], y], fill=ink, width=lw)

    # cells: text and their own borders (spans skip inner lines)
    for (rr, c), (text, rs, cs, f, kind) in cells.items():
        x0, x1, y0, y1 = xs[c], xs[c + cs], ys[rr], ys[rr + rs]
        if style == "grid":
            d.rectangle([x0, y0, x1, y1], outline=ink, width=lw)
        ls = lines[(rr, c)]
        th = len(ls) * lh
        ty = y0 + pady if kind not in ("label",) or rs == 1 else y0 + (y1 - y0 - th) // 2
        if kind == "head":
            ty = y0 + (y1 - y0 - th) // 2
        for k, ln in enumerate(ls):
            tw = d.textlength(ln, font=f)
            if kind in ("num", "range") and right[c]:
                tx = x1 - padx - tw
            elif kind in ("yesno", "code", "head") or (kind == "num"):
                tx = x0 + (x1 - x0 - tw) / 2
            else:
                tx = x0 + padx
            d.text((tx, ty + k * lh), ln, fill=0, font=f)
    if style == "grid":
        d.rectangle([xs[0], ys[0], xs[-1], ys[-1]], outline=ink, width=lw)
    elif style == "rows":
        for rr in range(R + 1):
            if rr == 0 or rr == R or all((r2, 0) not in cells or cells[(r2, 0)][1] == 1 or r2 + cells[(r2, 0)][1] <= rr
                                         or r2 >= rr for r2 in range(rr)):
                hline(ys[rr])
    elif style == "head":
        hline(ys[0]); hline(ys[len(head)]); hline(ys[-1])
    elif style == "box":
        d.rectangle([xs[0], ys[0], xs[-1], ys[-1]], outline=ink, width=lw)
        hline(ys[len(head)])

    # objects: rows and columns touching, full width / height
    objs = [("table", (xs[0], ys[0], xs[-1], ys[-1]))]
    objs += [("row", (xs[0], ys[i], xs[-1], ys[i + 1])) for i in range(R)]
    objs += [("column", (xs[k], ys[0], xs[k + 1], ys[-1])) for k in range(C)]
    for (rr, c), (text, rs, cs, f, kind) in cells.items():
        if kind == "section":
            objs.append(("projected_row_header", (xs[0], ys[rr], xs[-1], ys[rr + 1])))
        elif rs > 1 or cs > 1:
            objs.append(("spanning", (xs[c], ys[rr], xs[c + cs], ys[rr + rs])))

    # longest side at most 1000 px, like tatr.read
    s = min(1.0, 1000.0 / max(W, H))
    if rng.rand() < 0.3:
        s *= rng.uniform(0.6, 1.0)
    if s < 1.0:
        img = img.resize((max(1, int(W * s)), max(1, int(H * s))), Image.BILINEAR)
        objs = [(lab, tuple(v * s for v in b)) for lab, b in objs]
    return np.asarray(img, dtype=np.uint8), objs
