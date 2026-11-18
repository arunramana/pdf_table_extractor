"""Copied from soricm/table-extraction-benchmark, src/evaluation/metrics/teds.py
(MIT, see LICENSE). Needs: pip install table-recognition-metric==0.0.6"""
from table_recognition_metric import TEDS

from .utils import normalize_cell

_TEDS = None


def add_html(html: str) -> str:
    return "<html><body>" + html + "</body></html>"


def evaluate_TE_TEDS(pred_html, true_html):
    global _TEDS
    if _TEDS is None:
        _TEDS = TEDS(structure_only=False)
    pred_html_norm, true_html_norm = normalize_cell(pred_html), normalize_cell(true_html)
    # the paper only uses the normalised score
    return {"teds_norm": _TEDS(add_html(true_html_norm), add_html(pred_html_norm))}
