"""The optional Table Transformer fallback and language-model fill-in: rules
that need no model files, and that the pipeline is unchanged without them."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tablefind import TableFinder, find_tables  # noqa: E402
from tablefind.fillin import allowed, as_number  # noqa: E402
from tablefind.loader import Word  # noqa: E402
from tablefind.tatr import grid_from_objects  # noqa: E402

SAMPLE = ROOT / "examples" / "sample.pdf"


def test_numbers_keep_their_digits():
    assert as_number("1OO") == "100"
    assert allowed("1OO", "100")            # look-alike letters inside a number
    assert allowed("2O17", "2017")
    assert allowed("S72.590", "$72.590")    # $ read as S
    assert not allowed("S", "5")            # a lone S becomes no digit
    assert not allowed("2O17", "2018")      # never a different digit
    assert not allowed("12", "13")
    assert not allowed("1,2345", "12,345")  # separators stay where they are
    assert not allowed("-12.845", "-12,845")
    assert not allowed("EC8", "ECB")        # digits inside words stay
    assert allowed("Iucome", "Income")      # words: small spelling fixes
    assert not allowed("Total", "Grand")    # but not a different word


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
    import tablefind.fillin as F
    monkeypatch.setenv("TABLEFIND_TATR", str(tmp_path / "missing.onnx"))
    monkeypatch.setenv("TABLEFIND_LM", str(tmp_path / "missing"))
    monkeypatch.setattr(T, "_SESSION", None)
    monkeypatch.setattr(F, "_LM", None)
    plain = [t.html for t in find_tables(SAMPLE)]
    with_opts = [t.html for t in TableFinder(fallback=True, fill_words=True).find(SAMPLE)]
    assert plain == with_opts
