"""Small geometry helpers shared by every guesser and the benchmark.

All boxes are (x0, top, x1, bottom) in PDF points with the origin at the
top-left of the page, the same convention pdfplumber uses.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Sequence

BoxT = tuple[float, float, float, float]


def area(b: Sequence[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def union(a: Sequence[float], b: Sequence[float]) -> BoxT:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def union_all(boxes: Iterable[Sequence[float]]) -> BoxT:
    it = iter(boxes)
    out = tuple(next(it))
    for b in it:
        out = union(out, b)
    return out  # type: ignore[return-value]


def inter(a: Sequence[float], b: Sequence[float]) -> float:
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    return ix * iy if ix > 0 and iy > 0 else 0.0


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    i = inter(a, b)
    if i == 0:
        return 0.0
    return i / (area(a) + area(b) - i)


def overlap_small(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over the smaller box's area."""
    s = min(area(a), area(b))
    return inter(a, b) / s if s > 0 else 0.0


def near(a: Sequence[float], b: Sequence[float], gap: float) -> bool:
    return not (a[2] + gap < b[0] or b[2] + gap < a[0] or
                a[3] + gap < b[1] or b[3] + gap < a[1])


def pad(b: Sequence[float], p: float, w: float, h: float) -> BoxT:
    return (max(0.0, b[0] - p), max(0.0, b[1] - p),
            min(w, b[2] + p), min(h, b[3] + p))


class UnionFind:
    """Disjoint sets with path halving and union by size: near O(1) per op."""

    __slots__ = ("parent", "size")

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]

    def groups(self) -> list[list[int]]:
        g: dict[int, list[int]] = defaultdict(list)
        for i in range(len(self.parent)):
            g[self.find(i)].append(i)
        return list(g.values())


def connect_near(boxes: Sequence[Sequence[float]], gap: float,
                 cell: float = 24.0) -> list[list[int]]:
    """Group boxes that touch within `gap` using a uniform grid + union-find.

    Each box is dropped into every grid bucket it covers (after growing it by
    gap/2), so only boxes sharing a bucket are compared. Long rules cover many
    buckets, but the pair test is cheap and each pair is tested at most once
    per shared bucket, keeping this close to linear for real pages.
    """
    n = len(boxes)
    uf = UnionFind(n)
    if n < 2:
        return uf.groups()
    half = gap / 2
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, b in enumerate(boxes):
        gx0, gx1 = int((b[0] - half) // cell), int((b[2] + half) // cell)
        gy0, gy1 = int((b[1] - half) // cell), int((b[3] + half) // cell)
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                buckets[(gx, gy)].append(i)
    seen: set[tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        for x in range(len(members)):
            i = members[x]
            bi = boxes[i]
            for y in range(x + 1, len(members)):
                j = members[y]
                key = (i, j) if i < j else (j, i)
                if key in seen:
                    continue
                seen.add(key)
                if uf.find(i) != uf.find(j) and near(bi, boxes[j], gap):
                    uf.union(i, j)
    return uf.groups()


def merge_overlapping(boxes: Sequence[Sequence[float]], thresh: float = 0.5) -> list[list[int]]:
    """Group boxes whose overlap (over the smaller box) exceeds `thresh`.

    Sweep over boxes sorted by x0; only boxes whose x-ranges overlap are
    compared. Returns index groups.
    """
    n = len(boxes)
    uf = UnionFind(n)
    order = sorted(range(n), key=lambda i: boxes[i][0])
    active: list[int] = []
    for i in order:
        b = boxes[i]
        active = [j for j in active if boxes[j][2] > b[0]]
        for j in active:
            if overlap_small(b, boxes[j]) > thresh:
                uf.union(i, j)
        active.append(i)
    return uf.groups()
