"""OCRia-nano-1.5 (through LiteParse) on the benchmark pages, scored like ours.

    pip install liteparse            # 2.23 or later runs OCRia-nano-1.5
    lit models pull ocria-nano       # once, about 60 MB
    python bench/run_ocria_structure.py data/manifest_struct.jsonl \
        --out results/ocria --exclude-groups data/dev_groups.json
    python bench/run_structure.py score results/ocria --dev-groups data/dev_groups.json

LiteParse reads the PDF's text layer (OCR runs only where a page has none, which
no benchmark page needs), then OCRia-nano's LayoutNet finds the tables and their
rows, columns and spanning cells. Settings are LiteParse's defaults, with
``extract_blocks=True`` to get each table's box.

Each table's HTML is the one LiteParse writes into its Markdown: an HTML table
when there are spanning cells, otherwise a Markdown pipe table, turned into HTML
here cell for cell. The n-th table in the Markdown is paired with the n-th
table block (same reading order). If the counts differ on a page, that page's
tables are built from the blocks' cells instead (no spans) and counted in the
log. Text styling inside cells (underline, bold, superscript, Markdown escapes)
is dropped before scoring, as the answer keys and the other tools have none.

Timing matches bench/run_docling_structure.py: pages shuffled with the same
seed (``--limit 100`` gives the same 100 pages as bench/run_timing.py), one
untimed warm-up page, then wall time per ``LiteParse(...).parse(pdf)`` for that
one page. Pin the process to one core for the one-core figure
(``taskset -c 0`` on Linux; ``start /affinity 1`` on Windows) and set
``--workers 1``.
"""

from __future__ import annotations

import argparse
import html as htmllib
import os
import pickle
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_docling_structure import pages  # noqa: E402  same seed, same pages

TABLE_KINDS = {"table", "merged_table"}
_HTML_TABLE = re.compile(r"<table\b.*?</table>", re.S | re.I)


def _pipe_to_html(lines):
    """A Markdown pipe table (header, separator, body) as an HTML table."""
    def cells(line):
        s = line.strip()
        if s.startswith("|"):
            s = s[1:]
        if s.endswith("|") and not s.endswith("\\|"):
            s = s[:-1]
        return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", s)]

    rows = [cells(l) for l in lines if not re.fullmatch(r"\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*", l)]
    out = ["<table>"]
    for i, r in enumerate(rows):
        tag = "th" if i == 0 else "td"
        out.append("<tr>" + "".join(f"<{tag}>{htmllib.escape(c)}</{tag}>" for c in r) + "</tr>")
    out.append("</table>")
    return "".join(out)


def markdown_tables(md: str):
    """HTML of every table in LiteParse's Markdown for one page, in order."""
    found = [(m.start(), m.group(0)) for m in _HTML_TABLE.finditer(md)]
    masked = _HTML_TABLE.sub(lambda m: "\n" * m.group(0).count("\n"), md)
    lines = masked.split("\n")
    offs, pos = [], 0
    for l in lines:
        offs.append(pos)
        pos += len(l) + 1
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|") and i + 1 < len(lines) and re.match(r"\s*\|?\s*:?-{3,}", lines[i + 1]):
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            found.append((offs[i], _pipe_to_html(lines[i:j])))
            i = j
        else:
            i += 1
    return [h for _, h in sorted(found)]


_INLINE_TAGS = re.compile(r"</?(?:u|b|i|em|strong|sup|sub|s|del|mark)\b[^>]*>", re.I)
_MD_EMPHASIS = re.compile(r"(\*\*|__|~~)")
_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|$<>~])")


def strip_formatting(html: str) -> str:
    """Drop the Markdown/HTML text styling LiteParse puts inside cells (underline,
    bold, superscript, escapes). The answer keys and the other tools' HTML carry
    plain cell text, and the scorer would count the markup as wrong characters."""
    html = _INLINE_TAGS.sub("", html)
    html = _MD_EMPHASIS.sub("", html)
    return _MD_ESCAPE.sub(r"\1", html)


def block_html(b):
    rows = ([b.header] if b.header else []) + list(b.rows or [])
    return "<table>" + "".join(
        "<tr>" + "".join(f"<td>{htmllib.escape(c.text)}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--out", default="results/ocria")
    ap.add_argument("--exclude-groups", default=None)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="LiteParse num_workers")
    a = ap.parse_args()
    from liteparse import LiteParse
    import liteparse

    def parse(pdf, p):
        lp = LiteParse(output_format="markdown", target_pages=str(p), extract_blocks=True,
                       quiet=True, num_workers=a.workers, ocr_backend="ocria-nano")
        return lp.parse(pdf).pages[0]

    base = Path(a.manifest).resolve().parent
    rows = pages(a.manifest, a.exclude_groups, a.limit, a.datasets)
    parse(str(base / rows[0]["pdf"]), rows[0]["page"])  # warm-up: loads the models
    results, mismatched = [], 0
    for k, r in enumerate(rows, 1):
        pdf, p = str((base / r["pdf"]).resolve()), r["page"]
        t = time.perf_counter()
        boxes, html, err = [], [], {}
        try:
            pg = parse(pdf, p)
            ms = (time.perf_counter() - t) * 1000
            blocks = [b for b in (pg.blocks or []) if b.kind in TABLE_KINDS]
            md = markdown_tables(pg.markdown or "")
            if len(md) != len(blocks):
                mismatched += 1
                md = [block_html(b) for b in blocks]
            for b, h in zip(blocks, md):
                bb = b.bbox
                boxes.append(((bb.x, bb.y, bb.x + bb.width, bb.y + bb.height), 1.0))
                html.append(strip_formatting(h))
        except Exception as e:  # noqa: BLE001 - a crash counts as "found nothing"
            ms = (time.perf_counter() - t) * 1000
            err = {"ocria": f"{type(e).__name__}: {e}"[:200]}
        results.append({"pdf": pdf, "page": p, "dataset": r["dataset"], "group": r.get("group", pdf),
                        "gt": [tuple(b) for b in r["tables"]], "gt_html": r["html"],
                        "pred": {"ocria": boxes}, "html": {"ocria": html},
                        "ms": {"ocria": ms}, "err": err})
        if k % 50 == 0:
            print(f"  {k}/{len(rows)}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "raw.pkl", "wb") as fh:
        pickle.dump({"results": results, "methods": ["ocria"],
                     "liteparse": getattr(liteparse, "__version__", "?")}, fh)
    s = sorted(r["ms"]["ocria"] for r in results)
    errs = sum(1 for r in results if r["err"])
    print(f"ocria: {len(s)} pages, median {s[len(s) // 2]:.0f} ms, mean {sum(s) / len(s):.0f} ms, "
          f"{errs} errors, {mismatched} pages with tables built from blocks")


if __name__ == "__main__":
    main()
