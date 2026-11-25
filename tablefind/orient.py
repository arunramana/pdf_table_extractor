"""Sideways and upside-down text: pages and tables turned by a quarter turn.

Table finding and rows-and-columns read upright text. Text that runs up,
down or upside down (a landscape table on a portrait page, a page scanned
sideways, one table set sideways on an upright page) is read in a *view*:
the page turned by `k` quarter turns counter-clockwise, as `np.rot90(img, k)`
turns an image, so that the text is upright. A view is an ordinary
`PageData` whose `turn` is `k`; its width and height are swapped when `k` is
odd. Boxes found in a view are turned back with `box_to_page`.

Coordinates are points from the top-left corner of the page's own frame (the
frame the text layer uses, before any /Rotate), which is the frame boxes are
reported in.
"""

from __future__ import annotations

import math


def size(k: int, W: float, H: float) -> tuple[float, float]:
    """(width, height) after `k` quarter turns of a W x H page (or back)."""
    return (H, W) if k % 2 else (W, H)


def fwd(k: int, W: float, H: float):
    """Point (x, y) of the W x H page -> its place in the view turned by k."""
    k %= 4
    if k == 1:
        return lambda x, y: (y, W - x)
    if k == 2:
        return lambda x, y: (W - x, H - y)
    if k == 3:
        return lambda x, y: (H - y, x)
    return lambda x, y: (x, y)


def back(k: int, W: float, H: float):
    """Point (x, y) of the view turned by k -> its place on the W x H page."""
    k %= 4
    if k == 1:
        return lambda x, y: (W - y, x)
    if k == 2:
        return lambda x, y: (W - x, H - y)
    if k == 3:
        return lambda x, y: (y, H - x)
    return lambda x, y: (x, y)


def _map_box(f, b):
    (ax, ay), (bx, by) = f(b[0], b[1]), f(b[2], b[3])
    return (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))


def box_to_view(box, k: int, W: float, H: float):
    """A box on the W x H page, in the view turned by k."""
    return tuple(box) if k % 4 == 0 else _map_box(fwd(k, W, H), box)


def box_to_page(box, k: int, W: float, H: float):
    """A box in the view turned by k, on the W x H page."""
    return tuple(box) if k % 4 == 0 else _map_box(back(k, W, H), box)


def page_size(pd) -> tuple[float, float]:
    """(width, height) of the page a view `pd` was turned from."""
    return size(getattr(pd, "turn", 0), pd.width, pd.height)


def view_box_to_page(pd, box):
    """A box in view `pd`, in the frame of its page."""
    k = getattr(pd, "turn", 0)
    return tuple(box) if not k else box_to_page(box, k, *page_size(pd))


def segs_to_view(hs, vs, k: int, W: float, H: float):
    """Rules (as `PageData.hsegs` / `vsegs`) of the W x H page in the view
    turned by k; horizontal rules become vertical ones on odd turns."""
    if k % 4 == 0:
        return list(hs), list(vs)
    f = fwd(k, W, H)
    oh, ov = [], []
    for s in list(hs) + list(vs):
        x0, y0, x1, y1 = _map_box(f, s)
        if x1 - x0 >= y1 - y0:
            y = (y0 + y1) / 2
            oh.append((x0, y, x1, y))
        else:
            x = (x0 + x1) / 2
            ov.append((x, y0, x, y1))
    return oh, ov


def segs_to_page(hs, vs, k: int, W: float, H: float):
    """Rules of the view turned by k (a W x H page) back on the page."""
    return segs_to_view(hs, vs, (4 - k) % 4, *size(k, W, H))


def turn_of_direction(a: float, b: float) -> int:
    """Quarter turns that make text upright whose direction is (a, b) in PDF
    space (y up), e.g. the first row of a character's matrix."""
    if a == 0 and b == 0:
        return 0
    q = int(round(math.atan2(b, a) / (math.pi / 2))) % 4
    return (4 - q) % 4


def clusters(boxes, gap: float, gap_y: float | None = None) -> list[list[int]]:
    """Indexes of `boxes` (x0, top, x1, bottom) grouped: boxes within `gap`
    of each other across (`gap_y` up and down, default `gap`), directly or
    through others, share a group."""
    gy = gap if gap_y is None else gap_y
    n = len(boxes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    order = sorted(range(n), key=lambda i: boxes[i][0])
    for a in range(n):
        i = order[a]
        for b in range(a + 1, n):
            j = order[b]
            if boxes[j][0] - gap > boxes[i][2]:
                break
            if boxes[i][1] - gy <= boxes[j][3] and boxes[j][1] - gy <= boxes[i][3]:
                parent[find(i)] = find(j)
    out: dict = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return list(out.values())
