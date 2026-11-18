# PDF table extractor project brief

Nov 17, 2026

## Goal

Build a small, fast, open-source Python tool that pulls tables out of PDFs nearly as accurately as Docling, without PyTorch or a GPU.

- **Pitch:** close to Docling's accuracy, many times faster, installable with plain `pip`.
- **License:** MIT, so companies can use it freely.
- **Proof:** public benchmark scores anyone can reproduce.

## Why this project

Tables in PDFs are a known pain point for AI and data teams, and the free lightweight tools score far below the heavy AI ones.

- **Real demand:** AI document search, invoice processing and financial reports all need clean tables.
- **Hiring fit:** sits next to AI engineering and data engineering, the two hottest Python areas.
- **Clear story:** one honest benchmark chart makes a strong LinkedIn post.
- **Solo-friendly:** pure Python to start; Rust only if speed demands it.

## Scores to beat

The target is Docling, not pdfplumber: beating the lightweight tools is easy, getting close to Docling is the real test.

Scores are table accuracy from 0 to 1 (higher is better), from the [November 2025 benchmark](https://arxiv.org/abs/2511.16134). The data and code are public on [Zenodo](https://doi.org/10.5281/zenodo.20486310).

| Tool | Type | PubTables | Table-arXiv | Table-BRGM | ICDAR-2013 |
| --- | --- | --- | --- | --- | --- |
| pdfplumber | Rules | 0.22 | 0.12 | 0.54 | 0.41 |
| Camelot | Rules | 0.20 | 0.13 | 0.68 | 0.50 |
| PyMuPDF | Rules | 0.27 | 0.17 | 0.62 | 0.49 |
| Docling | AI models | 0.86 | 0.69 | 0.79 | 0.90 |
| Mathpix | Paid service | 0.88 | 0.79 | 0.82 | 0.89 |

- Rule-based tools do best on Word-made tables with grid lines (Table-BRGM) and worst on LaTeX paper tables (Table-arXiv).
- Other tools to watch: [OpenDataLoader PDF](https://emelia.io/hub/opendataloader-pdf-review) (Apache 2.0, Java core, claims 0.93 on its own benchmark).

## Lessons from Docling's code

Docling's AI only guesses a table's shape; the words come straight from the PDF, and much of its accuracy comes from hand-written rules.

| Docling step | What it does | Opening for us |
| --- | --- | --- |
| 1. Find the table | Renders the whole page; the Heron layout model boxes tables; rules drop guesses under 50% confidence and merge boxes overlapping 80%+ | Skip full-page rendering; use the PDF's own words and lines |
| 2. Read the shape | TableFormer squeezes the table to 448×448 pixels and writes tags one by one (`fcel`, `ecel`, `lcel`, `ucel`, `nl`), up to 1,024 | Blurry on big tables, slow, ignores exact word positions |
| 3. Place the words | Puts each PDF word into the predicted cell it overlaps; a ~9-step rule cleanup fixes sloppy boxes and orphan words | Exact positions mean far less cleanup |
| 4. Safety check | Discards a table with no row break or one cut off at the tag limit; keeps its text as plain text | Add our own fallback for one-row or one-column results |

Source: [Docling](https://github.com/docling-project/docling) and [docling-ibm-models](https://github.com/docling-project/docling-ibm-models), read November 2026.

## Approach: render only the table areas

Read the PDF's own clues first and do heavy work only on the small areas that need it.

```mermaid
flowchart LR
    A[Read words and lines<br/>no rendering] --> B[Guess table areas]
    B --> C{Scanned or unsure?}
    C -- no --> D[Build the table]
    C -- yes --> E[Render only that area]
    E -- same rules --> D
```

The guesser looks for clusters of drawn lines, words lined up in columns, dense numbers and "Table X" captions. It should be generous: an extra area costs a little time, a missed table is lost for good.

## Plan

Build and prove the table guesser first: if it misses a table, nothing later can recover it.

- [ ] Download the benchmark data from Zenodo and set up one scoring script
- [ ] Run pdfplumber, Camelot, PyMuPDF and Docling through it and match the paper's scores
- [ ] Read each PDF's words and drawn lines with pdfplumber
- [ ] Write the table guesser and measure how many real tables it finds (aim for nearly all)
- [ ] Build the rows-and-columns step and score it against the benchmark
- [ ] Render only guessed areas, only for scanned pages or unsure areas
- [ ] Measure time per page against Docling

## Parked for later and open questions

- **Small language model:** an optional helper for tables the rules are unsure about, or for questions like "is this row a header?" Kept optional to protect the no-PyTorch pitch.
- **Auto-tuning settings:** search over the rule settings (gap sizes, overlap thresholds) against the benchmark. Tune on some datasets and report scores only on a held-out one.
- **REA (Reverse Engineer Anything):** not used here; every competitor is open source, and decompiling closed tools adds legal risk.
- Open: which kind of table to focus on first (financial statements or research papers)?
- Open: what to name the tool (an original name, no brand names)?
- Open: has anyone shipped the same idea recently? Check GitHub, PyPI and Show HN before building.
