"""The optional Table Transformer fallback: rules that need no model files,
and that the pipeline is unchanged without them."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tablefind import TableFinder, find_tables  # noqa: E402
from tablefind.loader import Word  # noqa: E402
from tablefind.tatr import grid_from_objects  # noqa: E402

SAMPLE = ROOT / "examples" / "sample.pdf"


def test_grid_from_objects():
    # two rows, two columns, words placed by their centres; image = page points
    objs = [("row", .9, (0, 0, 100, 10)), ("row", .9, (0, 10, 100, 20)),
            ("column", .9, (0, 0, 50, 20)), ("column", .9, (50, 0, 100, 20)),
            ("row", .6, (0, 1, 100, 9))]   # a duplicate row, dropped
    words = [Word(5, 2, 20, 8, "a"), Word(60, 2, 70, 8, "b"), Word(5, 12, 20, 18, "c"), Word(60, 12, 70, 18, "d")]
    g = grid_from_objects(objs, words, lambda x, y: (x, y))
    assert [[c[0] for c in r] for r in g] == [["a", "b"], ["c", "d"]]
    objs.append(("spanning", .9, (0, 0, 100, 10)))
    g = grid_from_objects(objs, words, lambda x, y: (x, y))
    assert g[0] == [("a b", 2, 1)]


def test_no_model_files_no_change(monkeypatch, tmp_path):
    import tablefind.tatr as T
    monkeypatch.setenv("TABLEFIND_TATR", str(tmp_path / "missing.onnx"))
    monkeypatch.setattr(T, "_SESSION", None)
    plain = [t.html for t in find_tables(SAMPLE)]
    with_opts = [t.html for t in TableFinder(fallback=True).find(SAMPLE)]
    assert plain == with_opts


def test_tatr_model_argument(tmp_path):
    import tablefind.tatr as T
    try:
        TableFinder(fallback=True, tatr_model=tmp_path / "missing.onnx")
        assert T.model_path() == tmp_path / "missing.onnx" and not T.available()
    finally:
        T._PATH, T._SESSION = None, None
