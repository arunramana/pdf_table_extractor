"""The hybrid table finder: alignment/MDL candidates and neural-net boxes,
pooled and described by one feature vector for the LightGBM rescorer.

This is the code path both the public API (`tablefind.api`) and the
benchmark (`bench/methods.py`) run, so the benchmark measures what ships.
"""

from __future__ import annotations

from .align import FEATURES as ALIGN_FEATURES, feature_row, guess
from .geometry import overlap_small
from .loader import PageData
from .nn import TableNet, box_prob
from .refine import NO_REFINE, REFINE_FEATURES, variants

# One row per candidate: the alignment features, then what the net thinks of
# it, then whether it is a split/trimmed variant of another candidate.
NET_FEATURES = ["from_net", "net_inner", "net_ring", "net_score"]
FEATURES = ALIGN_FEATURES + NET_FEATURES + REFINE_FEATURES

BoxT = tuple  # (x0, top, x1, bottom)


def hybrid_candidates(pd: PageData, net: TableNet) -> list[tuple[BoxT, float, list[float]]]:
    """Every candidate on the page as (box, provisional score, features).

    The provisional score (mean of the alignment score and the net's inside
    probability, or the net's own box score) is what is used when no rescorer
    is available.
    """
    p = net.prob(pd)
    out = []
    for c in guess(pd):
        inner, ring = box_prob(p, c.box, pd)
        out.append((c.box, 0.5 * c.score + 0.5 * inner,
                    feature_row(c) + [0.0, inner, ring, 0.0] + NO_REFINE))
    for b, s in net.boxes(pd, p=p)[0]:
        inner, ring = box_prob(p, b, pd)
        out.append((b, s, [0.0] * len(ALIGN_FEATURES) + [1.0, inner, ring, s] + NO_REFINE))
    # split / trimmed readings of each box; the rescorer chooses
    seen = {tuple(b) for b, _, _ in out}
    na = len(ALIGN_FEATURES)
    for b, s, f in list(out):
        for nb, rf in variants(pd, b):
            if nb in seen:
                continue
            seen.add(nb)
            inner, ring = box_prob(p, nb, pd)
            out.append((nb, s, f[:na] + [f[na], inner, ring, f[na + 3]] + rf))
    return out


def nms(preds, thr: float = 0.5):
    """Keep the best-scored box among boxes that mostly overlap (intersection
    over the smaller box > thr). `preds` is a list of (box, score)."""
    kept = []
    for b, s in sorted(preds, key=lambda x: -x[1]):
        if all(overlap_small(b, k) <= thr for k, _ in kept):
            kept.append((b, s))
    return kept


def select(preds, min_score: float = 0.5) -> list[int]:
    """Indexes of the final tables among scored candidates: NMS, then keep
    scores >= min_score. Duplicate boxes are kept once, in input order."""
    keep_boxes = {tuple(b) for b, s in nms(preds) if s >= min_score}
    out, seen = [], set()
    for k, (b, _) in enumerate(preds):
        tb = tuple(b)
        if tb in keep_boxes and tb not in seen:
            seen.add(tb)
            out.append(k)
    return out
