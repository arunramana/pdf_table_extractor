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


def test_nn_only():
    _check_sample(find_tables(SAMPLE, method="nn"))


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
    for m in ("blend", "net", "learned", "rules"):
        _, grid = read_table(pd, t.box, m)
        assert len(grid) == 6 and all(sum(c[1] for c in r) == 5 for r in grid), m
    d.close()
