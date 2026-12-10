"""tablefind (text layer only) on every page of the extra BRGM reports: which pages have tables.
Writes DIR/manifest.jsonl rows {dataset, pdf, page, group, ours: [[box, score]]}.
usage: brgm_extra_find_pages.py DIR   (DIR/pdfs/*.pdf; default out/brgm_extra)"""
import json, glob, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]   # the repository
sys.path.insert(0, str(ROOT))
D = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out" / "brgm_extra"

def one(pdf):
    import pypdfium2 as pdfium
    from tablefind import TableFinder
    tf = TableFinder(words="pdf")
    doc = pdfium.PdfDocument(pdf); n = len(doc); out = []
    for p in range(1, n + 1):
        try:
            if len(doc[p - 1].get_textpage().get_text_range().strip()) < 50:
                continue
            ts = tf.find(doc, [p])
        except Exception:
            continue
        if ts:
            out.append(dict(dataset="brgm_extra", pdf=f"pdfs/{Path(pdf).name}", page=p,
                            group="brgm_extra:" + Path(pdf).stem, ours=[[list(t.box), t.score] for t in ts]))
    doc.close()
    return out

if __name__ == "__main__":
    pdfs = sorted(glob.glob(str(D / "pdfs" / "*.pdf")))
    with ProcessPoolExecutor(12) as ex:
        rows = [r for rs in ex.map(one, pdfs) for r in rs]
    with open(D / "manifest.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("pages with tables", len(rows), "tables", sum(len(r["ours"]) for r in rows))
