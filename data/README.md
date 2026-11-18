# Benchmark data (downloaded 2026-11-17)

## zenodo/  (arXiv 2511.16134, Zenodo 10.5281/zenodo.20486311 = code; data from HF marijanic/table-extraction-scientific-datasets)
- `icdar/`  ICDAR-2013 (corrected): 67 PDFs, 238 pages, 135 GT pages / 165 tables
- `brgm/`   Table-BRGM geology reports (FR/EN): 26 PDFs, 2003 pages, 251 GT pages / 346 tables
- Each has `pdfs/`, `images/<doc>_<page>.jpg`, `test/<doc>_<page>.xml` (Pascal VOC),
  `html/` (table HTML), `word/` (word boxes JSON), `grid/` (pickles, do not unpickle untrusted).
- GT coords: image pixels of a render scaled to height 1000 px, origin top-left, page index 0-based.
  PDF points = px * page_height_pt / 1000. Pages with no XML have no annotated table.
- ICDAR: 7 GT pages (eu-009b, us-011b, us-031b, us-035b) have no PDF/image in the archive.

## fintabnet/  (FinTabNet test split, random sample seed 0)
- `pdfs/<CO>_<YEAR>_page_<N>.pdf`: 800 single-page PDFs, 953 tables
- `annotations_fintabnet_c/<stem>_tables.json`: FinTabNet.c per-page tables, `pdf_table_bbox`
  in PDF points, origin TOP-left
- `gt_fintabnet_original_test.jsonl`: original FinTabNet rows for those pages, `bbox` in PDF
  points, origin BOTTOM-left
- `FinTabNet_1.0.0_table_test_full.jsonl`: full original test annotations (5903 pages); PDFs not downloaded
- Pages selected only where FinTabNet.c and original table counts agree and none excluded for detection.
