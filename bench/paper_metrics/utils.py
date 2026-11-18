"""normalize_cell, copied unchanged from soricm/table-extraction-benchmark,
src/evaluation/utils.py (MIT, see LICENSE)."""
import re


def normalize_cell(html: str) -> str:
    # TODO: remove attribute from tag (espacially table coords)
    # Warning, can have attribute
    if html is None:
        return ""
    html = re.sub(r"<caption>.*?</caption>", "", html, flags=re.DOTALL)
    html = re.sub(r"<thead", "<tr", html)
    html = re.sub(r"</thead>", "</tr>", html)
    html = re.sub(r"<th", "<td", html)
    html = re.sub(r"</th>", "</td>", html)
    html = re.sub(r"<tbody>", "", html)
    html = re.sub(r"</tbody>", "", html)
    html = re.sub(r"<table\b[^>]*>", "<table>", html)
    html_norm = re.sub(r"""\n""", "", html)
    return html_norm
