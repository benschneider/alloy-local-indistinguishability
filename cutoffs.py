"""Find the first separating diameter for the six pairs invisible to shell eight.

Fix a diametral segment and search only its common neighbors. A complete
word histogram on each maximal clique covers all subsets. Two independent
cell sources and clique implementations support the same check.
"""

from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from math import isqrt
import sys
from zipfile import ZipFile

from response import ORIGIN, dist, supports
from survey import BA, DIGEST, HERE, geometry, motif_words, prototypes


def segments(t):
    return [
        p
        for p in product(range(isqrt(t) + 1), repeat=3)
        if p[0] >= p[1] >= p[2] and dist(p) == t
    ]


def neighbors(t, endpoint):
    r = isqrt(t)
    return [
        p
        for p in product(range(-r, r + 1), repeat=3)
        if sum(p) % 2 == 0 and 0 < dist(p) <= t and 0 < dist(p, endpoint) <= t
    ]


def independent_sets(points, t):
    """Include or exclude a vertex of the incompatibility graph.

    A clique in the distance graph is an independent set here. An excluded
    vertex has to acquire a neighbor in the set for the result to be maximal.
    Isolated available vertices are mandatory.
    """
    conflict = [
        sum(1 << j for j, q in enumerate(points) if dist(p, q) > t) for p in points
    ]

    def visit(chosen, live, excluded):
        if not live:
            if not excluded:
                yield chosen
            return
        if any(
            excluded >> i & 1 and not mask & live for i, mask in enumerate(conflict)
        ):
            return
        pivot = max(
            (i for i in range(len(points)) if live >> i & 1),
            key=lambda i: (conflict[i] & live).bit_count(),
        )
        if not conflict[pivot] & live:
            yield chosen | live
            return
        bit = 1 << pivot
        rest = live ^ bit
        compatible = ~conflict[pivot]
        yield from visit(chosen | bit, rest & compatible, excluded & compatible)
        yield from visit(chosen, rest, excluded | bit)

    yield from visit(0, (1 << len(points)) - 1, 0)


def source_cells(pick):
    if sha256(BA.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("wrong BA10-18 archive")
    with ZipFile(BA) as archive:
        blocks = archive.read("ba10-18.xyz").decode().strip().split("\n\n")
    for block in blocks:
        name = block.splitlines()[1].split()[0]
        if name.startswith("AgCu-") and (idx := int(name.split("-")[1])) in pick:
            _, _, _, sites, key, spin = geometry(block)
            yield idx, sites, key, spin


def run(from_source=False):
    panel = json.loads((HERE / "pairs.json").read_bytes())["pairs"]
    pairs = [row["ids"] for row in panel if row["delta_p8"] == "0"]
    picked = {idx for pair in pairs for idx in pair}
    source = source_cells(picked) if from_source else prototypes()
    selected = {idx: (key, spin) for idx, _, key, spin in source if idx in picked}
    if len(selected) != 12 or len(pairs) != 6:
        raise ArithmeticError("unexpected pair set")
    counts = []
    for t in range(16, 22, 2):
        for endpoint in segments(t):
            interior = neighbors(t, endpoint)
            points = [ORIGIN, endpoint, *interior]
            words = {k: motif_words(*v, points) for k, v in selected.items()}
            if from_source:
                masks = independent_sets(interior, t)
            else:
                bits = {p: 1 << j for j, p in enumerate(interior)}
                masks = (
                    sum(bits[p] for p in clique)
                    for clique in supports(interior, t, True)
                )
            sizes = Counter()
            for selection in masks:
                mask = 3 | (selection << 2)
                sizes[mask.bit_count()] += 1
                for a, b in pairs:
                    if sorted(w & mask for w in words[a]) != sorted(
                        w & mask for w in words[b]
                    ):
                        raise ArithmeticError(("early distinction", t, mask, a, b))
            counts.append(
                dict(
                    squared=t,
                    segment=endpoint,
                    additional_sites=len(interior),
                    maximal=sum(sizes.values()),
                    by_size=dict(sorted(sizes.items())),
                )
            )
    if [row["maximal"] for row in counts] != [97, 2190, 2248, 39] or segments(22) != [
        (3, 3, 2)
    ]:
        raise ArithmeticError("wrong segment or maximal clique enumeration")
    p11 = {}
    for k, v in selected.items():
        law = motif_words(*v, [ORIGIN, (3, 3, 2)])
        p11[k] = F(sum((-1) ** w.bit_count() for w in law), len(law))
    if any(p11[a] - p11[b] != F(1, 24) for a, b in pairs):
        raise ArithmeticError("missing shell eleven witness")
    return dict(checks=counts, pairs=pairs, delta_p11="1/24")


if __name__ == "__main__":
    print(json.dumps(run(from_source="--source" in sys.argv), indent=2))
