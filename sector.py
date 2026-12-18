"""All FCC words with p8 = 1, using a 16-site conditioning and integer Walsh sums."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb, lcm
from collections import Counter
from certificates import C, D, energy as interaction, weights, classes
from response import require
from refit import KEYS, TERMS, NEIGHBORS, design


def walsh(a):
    stride = 1
    while stride < len(a):
        for block in range(0, len(a), 2 * stride):
            for i in range(block, block + stride):
                x, y = a[i], a[i + stride]
                a[i], a[i + stride] = x + y, x - y
        stride *= 2


# Primitive rows whose Cartesian span in half-edge units is 4 Z^3.
BOX = ((2, 2, 2), (0, 4, 0), (0, 0, 4))
LEX = tuple(
    tuple((sum(t) - x) % 4 for x in t) for t in product(range(2), range(4), range(4))
)
# Bits 16..31: the even-x half. Low 16: the other two planes.
SPLIT = sorted(LEX, key=lambda p: (p[0] % 2 == 0, p))


def permute(mask, before, after):
    return sum(1 << after.index(p) for j, p in enumerate(before) if mask >> j & 1)


def terms():
    require(len(set(LEX)) == 32, "incomplete cubic box")
    coeff = defaultdict(F)
    for key, stencil in zip(KEYS, TERMS, strict=True):
        unit = weights[key] / (32 * len(stencil))
        for p in SPLIT:
            for offsets in stencil:
                mask = 1 << SPLIT.index(p)
                for i in offsets:
                    q = tuple((x + y) % 4 for x, y in zip(p, NEIGHBORS[i]))
                    mask ^= 1 << SPLIT.index(q)
                coeff[mask] += unit * (-1) ** mask.bit_count()
    denominator = lcm(*(q.denominator for q in coeff.values()))
    odd = [0] * 65536
    mixed = []
    for mask, q in coeff.items():
        w = int(q * denominator)
        if mask >> 16:
            mixed.append((mask >> 16, mask & 65535, w))
        else:
            odd[mask] = w
    walsh(odd)
    return denominator, odd, mixed


def representatives():
    pts = SPLIT[16:]
    # Translations preserving the two halves, transverse permutations
    # and reflections. The action on the even half need not be faithful.
    actions = set()
    for t, axes, signs in product(
        pts, [(0, 1, 2), (0, 2, 1)], product((-1, 1), repeat=3)
    ):
        actions.add(
            tuple(
                pts.index(tuple((t[j] + signs[j] * p[axes[j]]) % 4 for j in range(3)))
                for p in pts
            )
        )
    sizes = Counter(classes(16, sorted(actions)))
    require(
        len(actions) == 128 and sum(sizes.values()) == 65536, "bad half-cell action"
    )
    return sorted(sizes.items())


def condition(a, mixed):
    """After fixing a, every remaining mixed term has degree at most two."""
    plane, low, high = [0] * 256, [0] * 4096, [0] * 4096
    for u, mask, w in mixed:
        if (u & a).bit_count() & 1:
            w = -w
        b, c = divmod(mask, 256)
        if c == 0:
            plane[b] += w
        elif b < 16:
            low[mask] += w
        else:
            require(b % 16 == 0, "term exceeds triangle order")
            high[(b >> 4) * 256 + c] += w
    for table in (plane, low, high):
        walsh(table)
    return plane, low, high


def enumerate_box():
    denominator, odd, mixed = terms()
    parts = representatives()
    choices = [tuple(c for c in range(256) if c.bit_count() == i) for i in range(9)]
    best = [(None, 0, 0)] * 33
    expanded = [0] * 33
    visited = 0
    for a, size in parts:
        k = a.bit_count()
        plane, low, high = condition(a, mixed)
        for b in range(256):
            h = b.bit_count()
            i, j, row = (b & 15) * 256, (b >> 4) * 256, b * 256
            # Translation by (1,1,0) exchanges the two halves. Count
            # the reflected population split only if it was omitted.
            for m in range(max(0, k - h), 9):
                n = k + h + m
                multiplicity = size * (1 if k == h + m else 2)
                expanded[n] += len(choices[m]) * multiplicity
                visited += len(choices[m])
                value, count, word = best[n]
                for c in choices[m]:
                    energy = plane[b] + low[i + c] + high[j + c] + odd[row + c]
                    if value is None or energy < value:
                        value, count, word = energy, multiplicity, (a << 16) + row + c
                    elif energy == value:
                        count += multiplicity
                best[n] = value, count, word
    minima = []
    for n, (value, count, word) in enumerate(best):
        require(expanded[n] == comb(32, n), "lost a population split")
        mask = permute(word, SPLIT, LEX)
        row = design(
            LEX,
            [(4, 0, 0), (0, 4, 0), (0, 0, 4)],
            [2 * (mask >> i & 1) - 1 for i in range(32)],
        )
        require(
            (row[1], interaction(row)) == (F(n, 32), F(value, denominator)),
            "direct score mismatch",
        )
        minima.append(dict(cu=n, numerator=value, labels=count, mask=mask))
    return dict(
        half_orbits=len(parts),
        visited=visited,
        expanded=sum(expanded),
        denominator=denominator,
        minima=minima,
    )


if __name__ == "__main__":
    tab = enumerate_box()
    entry = tab["minima"][18]
    require(
        (tab["half_orbits"], tab["visited"], entry["labels"]) == (949, 35167728, 48),
        "sector counts",
    )
    require(
        F(entry["numerator"], tab["denominator"]) == interaction(C) > interaction(D),
        "C16 minimum",
    )
    print(
        "Periods 4e_i on all three axes: 949 orbits, 35,167,728 scores, 48 minimizers at 18 Cu. C16 minus D (meV/atom)",
        float(1000 * (interaction(C) - interaction(D))),
    )
