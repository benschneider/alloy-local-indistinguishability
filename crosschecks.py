"""Independent checks of the midpoint law, conditional polynomial and nonattainment."""

from collections import Counter
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path

AXES = range(3)
BOX = [r for r in product(range(4), repeat=3) if sum(r) % 2 == 0]
MASK = 331092987
ZERO = (0, 0, 0)
ROWS = {
    "A": ((4, 0, 0), (2, 4, 0), (2, 0, 4)),
    "B": ((4, 0, 0), (2, 4, 2), (0, 0, 4)),
}
VARIANTS = list(product("AB", AXES))


def add(p, q):
    return tuple(x + y for x, y in zip(p, q))


def dist2(p, q=ZERO):
    return sum((x - y) ** 2 for x, y in zip(p, q))


def mod4(p):
    return tuple(x % 4 for x in p)


def cube(name):
    # Tile the 8^3 torus by all integer combinations of the two orders’ period matrices.
    occupations = {}
    for coeff in product(range(2), repeat=3):
        shift = tuple(sum(c * r[i] for c, r in zip(coeff, ROWS[name])) for i in AXES)
        for idx, r in enumerate(BOX):
            pos = tuple(x % 8 for x in add(r, shift))
            label = (MASK >> idx) & 1
            assert occupations.setdefault(pos, label) == label
    assert len(occupations) == 256
    return occupations


OCC = {name: cube(name) for name in "AB"}


def laws(motif):
    out = []
    for name, axis in VARIANTS:
        native = "AB".index(name)
        perm = list(AXES)
        perm[axis], perm[native] = perm[native], perm[axis]
        table = Counter()
        for t in BOX:
            word = tuple(
                OCC[name][tuple((r[perm[j]] + t[j]) % 8 for j in AXES)] for r in motif
            )
            table[word] += 1
        out.append(table)
    return out


def octa_count(word, name, axis):
    pairs = [sum(word[2 * i : 2 * i + 2]) for i in AXES]
    if sorted(pairs) == [0, 1, 2]:
        return 2
    if sorted(pairs) == [0, 2, 2]:
        match = int(pairs.index(0) == axis)
        return 1 + match if name == "A" else 2 * (1 - match)
    if sorted(pairs) == [1, 2, 2]:
        match = int(pairs.index(1) == axis)
        return 1 - match if name == "A" else 2 * match
    return 0


def maximal_and_midpoint():
    tetra = (ZERO, (0, 1, 1), (1, 0, 1), (1, 1, 0))
    octa = tuple(
        tuple(int(i == 0) + sign * int(i == j) for i in AXES)
        for j in AXES
        for sign in (-1, 1)
    )
    # Every clique containing a second neighbor fits the corresponding
    # octahedron. The first-neighbor cliques sit inside unit cubes.
    # Independently verify this reduction for every anchored clique.
    vertices = [r for r in product(range(-2, 3), repeat=3) if dist2(r) in (2, 4)]
    valid = set()
    boundary = {frozenset({ZERO})}
    while boundary:
        valid |= boundary
        boundary = {
            s | {r}
            for s in boundary
            for r in vertices
            if r not in s and all(dist2(r, p) <= 4 for p in s)
        }
    maximal = {s for s in valid if not any(s < t for t in valid)}
    assert Counter(map(len, maximal)) == {4: 8, 6: 6}
    expected = set()
    for r in (tetra, octa):
        for t in r:
            for signs in product((-1, 1), repeat=3):
                expected.add(
                    frozenset(tuple((p[j] - t[j]) * signs[j] for j in AXES) for p in r)
                )
    assert expected == maximal
    for motif in (tetra, octa):
        tables = laws(motif)
        for w in product((0, 1), repeat=len(motif)):
            for tab, (c, i) in zip(tables, VARIANTS):
                value = (
                    {2: 4, 3: 2}.get(sum(w), 0)
                    if motif == tetra
                    else octa_count(w, c, i)
                )
                assert tab[w] == value
            for i in AXES:
                assert 2 * tables[i][w] == sum(tables[3 + j][w] for j in AXES if j != i)
    for s in valid:
        h = laws(sorted(s))
        for i in AXES:
            assert h[i] + h[i] == h[3 + (i + 1) % 3] + h[3 + (i + 2) % 3]
    print("Maximal anchored cliques by size", dict(Counter(map(len, maximal))))
    print("Tetrahedron and octahedron count formulas verified")
    print(
        "Anchored motifs",
        len(valid),
        "midpoint checks",
        3 * sum(2 ** len(s) for s in valid),
    )


def pair(p):
    return tuple(
        Fraction(sum(n if a == b else -n for (a, b), n in tab.items()), 32)
        for tab in laws([ZERO, p])
    )


def pair_extension():
    third = [p for p in product(range(-2, 3), repeat=3) if dist2(p) == 6]
    assert len(third) == 24 and all(pair(p) == (0,) * 6 for p in third)
    v = tuple(b - a for a, b in zip(pair((0, 0, 2)), pair((2, 2, 0))))
    assert (min(v[:3]), min(v[3:])) == (Fraction(-1, 4), Fraction(-1, 8))
    print("All 24 third-shell pair correlations vanish across all variants")
    print("Pair-only example, optimized A and B", min(v[:3]), min(v[3:]))


def odd_cubic():
    target = frozenset(((1, 0, 1), (1, 1, 0), (1, 1, 2)))
    vecs = [p for p in product(range(-2, 3), repeat=3) if dist2(p) in (2, 4, 6)]
    counts, totals = Counter(), Counter()
    for p, q in combinations(vecs, 2):
        sides = tuple(sorted((dist2(p) // 2, dist2(q) // 2, dist2(p, q) // 2)))
        if sides[-1] > 3:
            continue
        for r in BOX:
            totals[sides] += 1
            if frozenset((r, mod4(add(r, p)), mod4(add(r, q)))) == target:
                counts[sides] += 1
    assert counts == {(1, 1, 2): 3}
    assert Fraction(counts[1, 1, 2], totals[1, 1, 2]) == Fraction(1, 384)
    print("The all-odd-x spin monomial has coefficient K112 / 384")


def nonattainment(path):
    # This is an alternative to the finite-sector search for *excluding*
    # equality. It presupposes the nonnegative decomposition of the shell-eight inequality.
    cert = json.loads(path.read_bytes())
    (part,) = [p for p in cert["parts"] if len(p["sites"]) == 19]
    raw = [mod4((j + k, i + k, i + j)) for i, j, k, _ in part["sites"]]
    sites = sorted(set(raw))
    assert len(sites) == 16
    shifts = [1 << sites.index(p) for p in raw]
    table = [0] * 65536
    for masks, c in part["terms"]:
        for mask in masks:
            # Every repeated Ag indicator is idempotent.
            out = 0
            for i in range(19):
                if mask >> i & 1:
                    out |= shifts[i]
            table[out] += c
    # Apply the subset zeta transform to all 2^16 inputs.
    for j in range(16):
        step = 1 << j
        for start in range(0, 65536, 2 * step):
            for i in range(start, start + step):
                table[i + step] += table[i]
    assert min(table) == 0
    zeros = [i for i, v in enumerate(table) if v == 0]
    assert len(zeros) == 1771

    def translated(t):
        return [BOX.index(mod4(add(r, t))) for r in sites]

    left, right = translated(ZERO), translated((2, 2, 2))
    assert set(left).isdisjoint(right)

    def halves(mapping):
        ret = [[] for _ in range(17)]
        for w in zeros:
            pos = sum(1 << i for j, i in enumerate(mapping) if w >> j & 1)
            ret[w.bit_count()].append(pos)
        return ret

    a, b = halves(left), halves(right)
    keep = [u | v for k in range(15) for u in a[k] for v in b[14 - k]]
    assert len(keep) == 449173
    print("Folded zero half-words", len(zeros), "pairs with 14 Ag", len(keep))
    survivors = []
    for t in BOX:
        idx = translated(t)
        keep = [
            word
            for word in keep
            if table[sum(((word >> i) & 1) << j for j, i in enumerate(idx))] == 0
        ]
        survivors.append(len(keep))
    assert not keep
    print("Survivors after lexicographically ordered translations", survivors)


def all_patches():
    from survey import patches
    from response import GROUP, transform

    def bit(name, t, p):
        return OCC[name][tuple(x % 8 for x in add(t, p))]

    words = {}
    for name in "AB":
        words[name] = [
            sum(bit(name, t, transform(g, p)) << i for i, p in enumerate(BOX))
            for g in GROUP
            for t in BOX
        ]
        unlike = sum(
            bit(name, t, ZERO) != bit(name, t, tuple(4 * int(i == j) for i in AXES))
            for t in BOX
            for j in AXES
        )
        assert unlike == {"A": 16, "B": 12}[name]
    supports = patches()
    assert len(supports) == 64
    for support in supports:
        hist = [Counter(word & support for word in words[name]) for name in "AB"]
        assert hist[0] == hist[1]
    print(
        "A and B agree on all 64 maximal supports. Shell eight has 16 vs 12 unlike pairs out of 96."
    )


def upper_sequence():
    from refit import design, NEIGHBORS
    from certificates import D, energy

    def cart(r):
        return tuple(sum(r) - x for x in r)

    # The first primitive coordinate of (x,y,z) is (y+z-x)/2.
    assert max(abs(sum(p) // 2 - p[0]) for p in NEIGHBORS) <= 3
    excesses = []
    for k in (2, 3, 4, 5):
        lengths = (4 * k, 2, 2)
        periods = [
            cart(tuple(n * int(i == j) for i in AXES)) for j, n in enumerate(lengths)
        ]
        sites = list(product(*map(range, lengths)))

        def spin(i, j, z):
            i %= 4 * k
            mask = 60 + int(i >= 2 * k)
            return 2 * ((mask >> (4 * (i % 2) + 2 * (j % 2) + z % 2)) & 1) - 1

        spins = [spin(*r) for r in sites]
        row = design(list(map(cart, sites)), periods, spins)
        assert row[1] == Fraction(9, 16)
        excesses.append(k * 1000 * (energy(row) - energy(D)))
        # Axial steps of 4 in Cartesian units have primitive entries +/-2.
        total = sum(
            spin(*r) * spin(*(x + (2 if j != axis else -2) for j, x in enumerate(r)))
            for r in sites
            for axis in AXES
        )
        assert Fraction(total, 3 * len(sites)) == 1 - Fraction(1, 4 * k)
    assert len(set(excesses)) == 1 and round(excesses[0], 9) == Fraction(
        53258704, 10**9
    )
    print(
        "Upper sequence for k = 2 to 5, k times the interaction excess (meV/atom)",
        float(excesses[0]),
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    all_patches()
    upper_sequence()
    maximal_and_midpoint()
    pair_extension()
    odd_cubic()
    nonattainment(Path(__file__).with_name("data") / "domain.json")
