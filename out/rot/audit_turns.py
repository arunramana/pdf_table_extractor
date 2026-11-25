"""How often does scan mode turn a page that is upright? Runs text_turn on
every scan-benchmark page (upright pages: answer is 0) under simulated scans,
reusing the OCR cache. usage: python out/rot/audit_turns.py PRESET [PRESET...]"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = r"C:\coding\pdf_table_extractor"
sys.path.insert(0, ROOT)
sys.path.insert(0, ROOT + r"\bench")


def one(job):
    pdf, page, preset = job
    os.environ["TABLEFIND_OCR_CACHE"] = ROOT + r"\out\noise\ocrcache"
    os.environ["TABLEFIND_DEGRADE"] = preset
    import degrade
    degrade.install()
    import pypdfium2 as pdfium
    from tablefind import ocr
    doc = pdfium.PdfDocument(pdf)
    doc._tf_name = os.path.basename(pdf)
    r = ocr.deskew(ocr.render(doc, page - 1))
    res = ocr._ocr(r.img)
    b = ocr._line_boxes(res)
    k, groups = ocr.text_turn(r.img, res)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    wide = w >= ocr.TALL * h
    up, down = ocr._cls_votes(r.img, ocr._largest(b[wide])) if wide.sum() else (0, 0)
    doc.close()
    return pdf, page, preset, k, len(groups), down / max(1e-9, up + down)


if __name__ == "__main__":
    jobs = []
    for man in ("scan_subset.jsonl", "scan_dev.jsonl"):
        for l in open(os.path.join(ROOT, "data", man), encoding="utf-8"):
            d = json.loads(l)
            if not d.get("rotation"):
                for p in sys.argv[1:]:
                    jobs.append((os.path.join(ROOT, "data", d["pdf"]), d["page"], p))
    os.environ["TABLEFIND_OCR_THREADS"] = "1"
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(one, jobs, chunksize=2))
    for p in sys.argv[1:]:
        rs = [r for r in res if r[2] == p]
        shares = sorted(r[5] for r in rs)
        print(p, len(rs), "pages; turned:", sum(r[3] != 0 for r in rs), "with sideways groups:",
              sum(r[4] > 0 for r in rs), "; upside-down share max/p99:",
              round(shares[-1], 2), round(shares[int(0.99 * len(shares))], 2))
        for r in rs:
            if r[3] or r[4] or r[5] > 0.4:
                print("  ", os.path.basename(r[0]), r[1], "turn", r[3], "groups", r[4], "share", round(r[5], 2))
