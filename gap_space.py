"""Exact dimension of the 24-gap image under bounded-range product models.

Within each gap the composition is fixed. The main rank uses one coefficient
per product across all compositions. Independent fits restrict and project
this same space to the indices of each composition before summing ranks.
"""

from collections import Counter, defaultdict
import json
from math import gcd
import sys

from cutoffs import neighbors, segments, source_cells
from response import ORIGIN, dist, supports
from survey import HERE, motif_words, prototypes


class Basis:
    """Keep original witnesses. Eliminate over the rationals using integers."""

    def __init__(self):
        self.pivots = {}
        self.witnesses = []

    def add(self, row, motif=None):
        v = row
        for j in range(len(v)):
            if v[j] == 0:
                continue
            if j not in self.pivots:
                factor = gcd(*v)
                self.pivots[j] = tuple(w // factor for w in v)
                self.witnesses.append((row, motif))
                return
            p = self.pivots[j]
            v = tuple(p[j] * a - v[j] * b for a, b in zip(v, p, strict=True))

    def __len__(self):
        return len(self.pivots)


def by_composition(basis, groups):
    dimensions = []
    for m in range(1, 8):
        subspace = Basis()
        for row, _ in basis.witnesses:
            subspace.add(tuple(row[i] for i, n in enumerate(groups) if n == m))
        dimensions.append(len(subspace))
    return dimensions


def endpoint_data(cells, t, end):
    sites = [ORIGIN, end, *neighbors(t, end)]
    laws = [motif_words(*cell, sites) for cell in cells]
    # One bit per translated cubic frame and one integer per site per cell.
    # XOR of site columns records the parity of the number of Cu atoms.
    columns = [
        [sum(((word >> j) & 1) << k for k, word in enumerate(words)) for words in laws]
        for j in range(len(sites))
    ]
    compatible = [
        sum(1 << k for k in range(j + 1, len(sites)) if dist(p, sites[k]) <= t)
        for j, p in enumerate(sites)
    ]
    return sites, laws, columns, compatible


def full_words(data, pairs):
    """All maximal words at diameter 2a. Subsets follow by marginalization."""
    sites, laws, _, _ = data
    flags = {p: 1 << j for j, p in enumerate(sites)}
    vectors = set()
    count = 0
    for clique in supports(sites[2:], 16, True):
        mask = 3 | sum(flags[p] for p in clique)
        differences = defaultdict(lambda: [0] * len(pairs))
        for i, (a, b) in enumerate(zip(laws[::2], laws[1::2], strict=True)):
            counts = Counter(w & mask for w in a)
            counts.subtract(w & mask for w in b)
            for w, value in counts.items():
                if value:
                    differences[w][i] = value
        vectors.update(tuple(v) for v in differences.values())
        count += 1
    basis = Basis()
    for v in sorted(vectors):
        basis.add(v)
    # Equal columns of this matrix force identical gaps at any body order.
    classes = defaultdict(list)
    for row, signature in zip(pairs, zip(*sorted(vectors)), strict=True):
        if any(signature):
            classes[signature].append(row["ids"])
        elif row["delta_p8"] != "0":
            raise ArithmeticError("missing pair contrast")
    coupled = sorted(v for v in classes.values() if len(v) > 1)
    if count != 97 or len(basis) != len(classes) or list(map(len, coupled)) != [2] * 6:
        raise ArithmeticError("unexpected full-word image")
    return len(basis), coupled


def products(data, order):
    """All cliques of the requested size containing the diametral segment."""
    sites, _, columns, compatible = data
    n = len(columns[0])

    def visit(mask, selected, parity):
        if len(selected) == order:
            # The actual contrasts are these counts times 2*(-1)^order/384.
            # Use the signed integer numerator after multiplying by 192.
            counts = [x.bit_count() for x in parity]
            v = tuple(counts[j + 1] - counts[j] for j in range(0, n, 2))
            yield (tuple(-x for x in v) if order % 2 else v), selected
            return
        while mask.bit_count() >= order - len(selected):
            bit = mask & -mask
            mask ^= bit
            j = bit.bit_length() - 1
            other = [x ^ y for x, y in zip(parity, columns[j], strict=True)]
            yield from visit(mask & compatible[j], (*selected, sites[j]), other)

    initial = [a ^ b for a, b in zip(columns[0], columns[1], strict=True)]
    yield from visit(compatible[0] & compatible[1], tuple(sites[:2]), initial)


def analyze(from_source=False):
    pairs = json.loads((HERE / "pairs.json").read_bytes())["pairs"]
    groups = [p["cu"] for p in pairs]
    ids = [i for p in pairs for i in p["ids"]]
    if len(ids) != len(set(ids)) or len(ids) != 48:
        raise ArithmeticError("pairs must be disjoint")
    source = source_cells(set(ids)) if from_source else prototypes()
    library = {i: (key, spin) for i, _, key, spin in source if i in ids}
    cells = [library[i] for i in ids]
    order_range = range(2, 7)
    previous = {m: Basis() for m in order_range}
    records = []
    for t in (16, 18, 20, 22):
        lenses = [endpoint_data(cells, t, end) for end in segments(t)]
        if t == 16:
            maximum, coupled = full_words(lenses[0], pairs)
        else:
            # cutoffs.py proves that six coordinates stay zero through t=20.
            maximum = 18 if t < 22 else 24
        basis = Basis()
        dimensions, projected = [], []
        for m in order_range:
            for v, shape in previous[m].witnesses:
                basis.add(v, shape)
            seen = set()
            for data in lenses:
                if len(basis) == maximum:
                    break
                for v, shape in products(data, m):
                    if v not in seen:
                        basis.add(v, shape)
                        seen.add(v)
                        if len(basis) == maximum:
                            break
            dimensions.append(len(basis))
            projected.append(by_composition(basis, groups))
            previous[m] = basis
            basis = Basis()
            for v, shape in previous[m].witnesses:
                basis.add(v, shape)
        if len(basis) != maximum:
            raise ArithmeticError("upper bound not attained")
        records.append(
            dict(
                shell=t // 2,
                ranks=dimensions,
                ranks_by_cu_count=projected,
                witnesses=[shape for _, shape in basis.witnesses],
            )
        )
    return dict(orders=list(order_range), equal_gaps_at_shell8=coupled, records=records)


if __name__ == "__main__":
    print(json.dumps(analyze(from_source="--source" in sys.argv), indent=2))
