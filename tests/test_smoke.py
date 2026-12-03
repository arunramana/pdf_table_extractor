"""Quick checks that need no benchmark data: `python -m pytest tests` (or run
this file directly). For the full regression check see bench/snapshot.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tablefind import Table, find_tables  # noqa: E402
from tablefind.__main__ import main as cli  # noqa: E402

SAMPLE = ROOT / "examples" / "sample.pdf"
SAMPLE2 = ROOT / "examples" / "sample-table.pdf"


def _check_sample(tables):
    assert [t.page for t in tables] == [1, 2]
    for t in tables:
        assert isinstance(t, Table) and t.score >= 0.5
        assert len(t.rows) == 6 and all(len(r) == 5 for r in t.rows)
        assert t.html.startswith("<table><tr><td>")


def test_hybrid():
    _check_sample(find_tables(SAMPLE))


def test_inputs():
    a = find_tables(str(SAMPLE), pages=[2])
    b = find_tables(SAMPLE.read_bytes(), pages=[2])
    assert [(t.box, t.rows) for t in a] == [(t.box, t.rows) for t in b]
    assert len(a) == 1 and a[0].page == 2


def test_two_tables_one_page():
    tables = find_tables(SAMPLE2)
    assert len(tables) == 2
    assert tables[0].rows[0] == ["ID", "Name", "Category", "Value", "Status"]
    assert tables[0].rows[1][3] == "$100.00"


def test_cli(tmp_path=None):
    import tempfile
    out = Path(tmp_path or tempfile.mkdtemp())
    assert cli([str(SAMPLE2), "--out", str(out)]) == 0
    rep = json.loads((out / "sample-table_tables.json").read_text(encoding="utf-8"))
    assert len(rep) == 2 and (out / rep[0]["html"]).exists()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_structure_methods():
    """Every rows-and-columns method reads the sample table the same way."""
    import pypdfium2 as pdfium
    from tablefind.loader import load_pdfium
    from tablefind.structure import read_table
    t = find_tables(SAMPLE, pages=[1])[0]
    d = pdfium.PdfDocument(str(SAMPLE))
    pd = load_pdfium(d, 0)
    for m in ("blend", "net", "learned"):
        _, grid = read_table(pd, t.box, m)
        assert len(grid) == 6 and all(sum(c[1] for c in r) == 5 for r in grid), m
    d.close()


# ------------------------------------------------------- words from the image
SCANNED = ROOT / "examples" / "sample-scanned.pdf"   # sample.pdf's pages as JPEG pictures only


def _have_ocr():
    import importlib.util
    return importlib.util.find_spec("rapidocr") is not None


def test_image_rules():
    """Drawn rules are found from pixels: long thin dark runs, not text."""
    import numpy as np
    from tablefind.ocr import Raster, image_rules
    img = np.full((200, 300), 255, np.uint8)
    img[50:52, 20:280] = 0          # a horizontal rule, 2 px thick
    img[10:190, 150] = 0            # a vertical rule
    img[100:130, 40:60] = 0         # a blob (a letter): too short and thick for a rule
    hs, vs = image_rules(Raster(img, 10.0, 20.0, 2.0))   # 2 px per point, offset (10, 20)
    assert len(hs) == 1 and len(vs) == 1
    x0, y, x1, _ = hs[0]
    assert abs(x0 - 20.0) < 1 and abs(x1 - 150.0) < 1 and abs(y - 45.5) < 1
    assert abs(vs[0][0] - 85.25) < 1


def test_scanned_pdf():
    """A page with no text layer is read from its picture, with the same result."""
    if not _have_ocr():
        return
    tables = find_tables(SCANNED)
    _check_sample(tables)
    assert all(t.source == "image" for t in tables)
    text = find_tables(SAMPLE)
    assert [t.rows for t in tables] == [t.rows for t in text]
    assert find_tables(SCANNED, words="pdf") == []


def test_words_from_image():
    """words="image" rebuilds a born-digital table from its rendered area."""
    if not _have_ocr():
        return
    a = find_tables(SAMPLE, pages=[1])
    b = find_tables(SAMPLE, pages=[1], words="image")
    assert b[0].source == "image" and a[0].source == "pdf"
    assert a[0].rows == b[0].rows


def test_deskew():
    """A scan tilted by 1.5 degrees is straightened before OCR and gives the
    same table as the text layer."""
    import numpy as np
    from PIL import Image
    from tablefind.ocr import Raster, deskew, estimate_skew
    if not _have_ocr():
        return
    import io
    import pypdfium2 as pdfium
    page = pdfium.PdfDocument(str(SAMPLE))[0]
    img = page.render(scale=300 / 72, grayscale=True).to_pil().convert("L")
    tilted = img.rotate(1.5, resample=Image.BILINEAR, fillcolor=255)
    assert abs(estimate_skew(np.asarray(tilted)) + 1.5) <= 0.1
    straight = deskew(Raster(np.asarray(tilted), 0.0, 0.0, 1.0))
    assert abs(estimate_skew(straight.img)) <= 0.1
    buf = io.BytesIO()
    tilted.save(buf, "PDF", resolution=300.0)
    tables = find_tables(buf.getvalue())
    assert len(tables) == 1 and tables[0].source == "image"
    assert tables[0].rows == find_tables(SAMPLE, pages=[1])[0].rows


def test_noisy_scan_word_boxes():
    """Specks and dust around a text line do not stretch its word boxes, and a
    noisy scan of the sample gives the same table as the text layer."""
    import io
    import numpy as np
    from PIL import Image
    from tablefind.ocr import _despeckle, _ink_band
    ink = np.zeros((60, 200), bool)
    for c in range(10, 190, 5):
        ink[20:32, c:c + 2] = True                   # a text line: rows 20..31
    ink[3, 50] = ink[55, 120] = ink[8, 170] = True   # specks above and below
    clean = _despeckle(ink, 200 / 72)
    assert clean[20:32].sum() == ink[20:32].sum() and not clean[:20].any()
    assert _ink_band(clean, 0, 0, 200, 60, 200 / 72) == (20, 32)
    if not _have_ocr():
        return
    import pypdfium2 as pdfium
    page = pdfium.PdfDocument(str(SAMPLE))[0]
    a = np.asarray(page.render(scale=200 / 72, grayscale=True).to_pil().convert("L"), np.float32)
    rng = np.random.default_rng(0)
    a = 40 + a * (225 - 40) / 255 + rng.normal(0, 10, a.shape)   # gray paper and ink, noise
    dust = rng.random(a.shape) < 0.002
    a[dust] = rng.uniform(0, 120, int(dust.sum()))
    buf = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, "PDF", resolution=200.0)
    tables = find_tables(buf.getvalue())
    assert len(tables) == 1 and tables[0].source == "image"
    assert tables[0].rows == find_tables(SAMPLE, pages=[1])[0].rows


def test_ocr_font_boxes():
    """OCR words are re-boxed one font size tall on their baseline for rows
    and columns, so a wrapped cell's lines are evenly spaced whatever their
    letters (a line without descenders used to look further away)."""
    from tablefind.loader import Word
    from tablefind.structure_learned import ASC, _font_boxes
    # 10 pt text, lines 12 pt apart; ink boxes differ (descenders or not)
    lines = [[Word(0, 100, 30, 107.2, "Time", True, 107.2, 7.2)],
             [Word(0, 112, 30, 121.5, "taken", True, 119.2, 7.2)],
             [Word(0, 124, 30, 131.2, "to", True, 131.2, 7.2 * 0.9)],
             [Word(40, 100, 60, 107.2, "12", False)]]
    out = _font_boxes(lines)
    size = 7.2 / ASC
    assert abs(out[0][0].bottom - out[0][0].top - size) < 1e-6
    gaps = [out[k + 1][0].top - out[k][0].bottom for k in range(2)]
    assert abs(gaps[0] - gaps[1]) < 1e-6
    assert out[3][0] is lines[3][0]   # text-layer words are left alone


# ------------------------------------------------------ sideways and upside down
def _turned_pdf(k: int, src=SAMPLE2, rotate: int = 0) -> bytes:
    """Page 1 of `src` with its content turned by k quarter turns
    counter-clockwise on a page that fits it (and /Rotate `rotate`)."""
    import io
    import pypdfium2 as pdfium
    s = pdfium.PdfDocument(str(src))
    w, h = s[0].get_size()
    d = pdfium.PdfDocument.new()
    W, H = (h, w) if k % 2 else (w, h)
    page = d.new_page(W, H)
    po = d.page_as_xobject(0, d) if False else s.page_as_xobject(0, d).as_pageobject()
    shift = {0: (0, 0), 1: (h, 0), 2: (w, h), 3: (0, w)}[k]
    po.transform(pdfium.PdfMatrix().rotate(90 * k, ccw=True).translate(*shift))
    page.insert_obj(po)
    if rotate:
        page.set_rotation(rotate)
    page.gen_content()
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_orient_boxes():
    """Boxes and points turned into a view and back land where they started."""
    from tablefind.orient import back, box_to_page, box_to_view, fwd, turn_of_direction
    b = (10.0, 20.0, 50.0, 30.0)
    for k in range(4):
        assert box_to_page(box_to_view(b, k, 600, 800), k, 600, 800) == b
        x, y = fwd(k, 600, 800)(10, 20)
        assert back(k, 600, 800)(x, y) == (10, 20)
    # text running up (PDF y up) is read turned clockwise: three quarter turns
    assert [turn_of_direction(*d) for d in ((1, 0), (0, 1), (-1, 0), (0, -1))] == [0, 3, 2, 1]


def test_turned_pages():
    """A table turned sideways or upside down on its page reads the same as
    upright, with its box on the turned page."""
    from tablefind.orient import box_to_view
    ref = find_tables(SAMPLE2)
    for k in (1, 2, 3):
        tables = find_tables(_turned_pdf(k))
        assert [t.rows for t in tables] == [t.rows for t in ref], k
        assert {t.rotation for t in tables} == {(360 - 90 * k) % 360}
        import pypdfium2 as pdfium
        w, h = pdfium.PdfDocument(str(SAMPLE2))[0].get_size()
        for t, r in zip(tables, ref):
            want = box_to_view(r.box, k, w, h)
            assert max(abs(a - b) for a, b in zip(t.box, want)) < 1.0, (k, t.box, want)
    # a landscape page: content turned, /Rotate shows it upright
    tables = find_tables(_turned_pdf(1, rotate=90))
    assert [t.rows for t in tables] == [t.rows for t in ref]


def test_sideways_table_beside_upright():
    """An upright table and a sideways one on the same page are both read."""
    import io
    import pypdfium2 as pdfium
    s = pdfium.PdfDocument(str(SAMPLE2))
    w, h = s[0].get_size()
    d = pdfium.PdfDocument.new()
    page = d.new_page(w + h, h)
    page.insert_obj(s.page_as_xobject(0, d).as_pageobject())
    po = s.page_as_xobject(0, d).as_pageobject()
    po.transform(pdfium.PdfMatrix().rotate(90, ccw=True).translate(w + h, 0))
    page.insert_obj(po)
    page.gen_content()
    buf = io.BytesIO()
    d.save(buf)
    tables = find_tables(buf.getvalue())
    ref = [t.rows for t in find_tables(SAMPLE2)]
    up = [t.rows for t in tables if t.rotation == 0]
    side = [t.rows for t in tables if t.rotation == 270]
    assert up == ref and side == ref


def test_sideways_scan():
    """A sideways scan is turned upright before OCR."""
    if not _have_ocr():
        return
    import io
    import pypdfium2 as pdfium
    from PIL import Image
    page = pdfium.PdfDocument(str(SAMPLE))[0]
    img = page.render(scale=200 / 72, grayscale=True).to_pil().convert("L")
    for turn in (Image.ROTATE_90, Image.ROTATE_180):
        buf = io.BytesIO()
        img.transpose(turn).save(buf, "PDF", resolution=200.0)
        tables = find_tables(buf.getvalue())
        assert len(tables) == 1 and tables[0].source == "image"
        assert tables[0].rows == find_tables(SAMPLE, pages=[1])[0].rows


def test_detect_decode():
    """Two tables whose insides touch stay apart: each core is one table."""
    import numpy as np
    from tablefind.detect import decode
    p_in = np.zeros((40, 30), np.float32)
    p_core = np.zeros_like(p_in)
    p_in[2:18, 2:28] = 1
    p_in[18:38, 2:28] = 1     # touches the first
    p_core[6:14, 7:23] = 1
    p_core[22:34, 7:23] = 1
    boxes = sorted(b for b, _ in decode(p_in, p_core))
    assert boxes == [(2, 2, 28, 18), (2, 18, 28, 38)]


def test_scan_detector():
    """words="scan" finds the tables from pixels first, then reads only them."""
    if not _have_ocr():
        return
    import pypdfium2 as pdfium
    from tablefind.ocr import read_views
    doc = pdfium.PdfDocument(str(SAMPLE))
    views = read_views(doc, 0, "scan")
    assert views[0].det, "the detector found no table"
    assert [t.rows for t in find_tables(SAMPLE, pages=[1], words="scan")] == \
        [t.rows for t in find_tables(SCANNED, pages=[1])]


def test_options_checked():
    """scan, ocr_threads and tatr_model are TableFinder arguments (their
    TABLEFIND_* environment variables are only the defaults)."""
    import pytest
    from tablefind import TableFinder
    with pytest.raises(ValueError):
        TableFinder(scan="sideways")
    if _have_ocr():
        import pypdfium2 as pdfium
        from tablefind.ocr import read_views
        doc = pdfium.PdfDocument(str(SAMPLE))
        assert not read_views(doc, 0, "scan", scan="page")[0].det   # whole page, no detector
