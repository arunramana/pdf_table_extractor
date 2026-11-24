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
from .orient import view_box_to_page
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


# A box found in one view is dropped when more than this share of the text
# inside it (by characters) runs in another direction: it is read in that
# direction's view instead.
WRONG_WAY = 0.5


def wrong_way(views):
    """A test `f(view_index, page_box) -> bool`: is the text inside the box
    mostly turned against that view? Always False on a page with one view."""
    if len(views) < 2:
        return lambda vi, box: False
    seen, words = set(), []
    for pd in views:
        for w in pd.words:
            b = view_box_to_page(pd, (w.x0, w.top, w.x1, w.bottom))
            key = (round(b[0]), round(b[1]), w.text)
            if key not in seen:
                seen.add(key)
                words.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, len(w.text), w.turn))

    def test(vi, box):
        k = views[vi].turn
        n = other = 0
        for cx, cy, m, t in words:
            if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]:
                n += m
                other += m * (t != k)
        return n > 0 and other > WRONG_WAY * n
    return test


def view_candidates(views, net: TableNet):
    """`hybrid_candidates` of every view of a page, as (view index, box in
    the view, box on the page, provisional score, features); boxes read the
    wrong way round (`wrong_way`) are left out."""
    bad = wrong_way(views)
    out = []
    for vi, pd in enumerate(views):
        for b, s, f in hybrid_candidates(pd, net):
            pb = view_box_to_page(pd, b)
            if not bad(vi, pb):
                out.append((vi, b, pb, s, f))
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
