"""Radius versus diameter in the public BA10-18 AgCu FCC catalog.
Run python3 -I -B site_panel.py ba10-18.zip > site_panel.json.
Uses only the standard library. No project code, fitted parameters or energies.
"""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from math import comb, gcd
from pathlib import Path
from sys import argv
from zipfile import ZipFile

SOURCE = "4a262d0f70a0397dd2cc412ca721216c4c27ce708a1d57b85927e3a869c5d828"
FRAMES = tuple(product(permutations(range(3)), product((-1, 1), repeat=3)))
SHELLS = [
    [p for p in product(range(-3, 4), repeat=3) if sum(t * t for t in p) == 2 * j]
    for j in range(7)
]
BOX = [p for p in product(range(4), repeat=3) if sum(p) % 2 == 0]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def to_primitive(p):
    """Integer coordinates on the primitive FCC torus (Z/8)^3."""
    require(sum(p) % 2 == 0, "not an FCC point")
    return tuple((sum(p) // 2 - x) % 8 for x in p)


def shift(p, t):
    return tuple((a + b) % 8 for a, b in zip(p, t, strict=True))


def construct(lines):
    """Tile 512 primitive sites. Every index-8 period contains 8 Z^3."""
    raw = [[Q(x) for x in line.split()[-3:]] for line in lines[2:]]
    h = min(abs(x) for v in raw for x in v if x)
    require(all(x % h == 0 for v in raw for x in v), "noninteger coordinates")
    points = [to_primitive([int(x / h) for x in v]) for v in raw]
    basis = points[:8]
    periods = {(0, 0, 0)}
    for v in points[8:]:
        periods = {shift(t, tuple(k * x for x in v)) for k in range(8) for t in periods}
    labels = [{"Ag": 0, "Cu": 1}[s.split()[0]] for s in lines[2:10]]
    occ = {shift(t, b): s for t in periods for b, s in zip(basis, labels, strict=True)}
    require(len(occ) == 512 and len(periods) == 64, "invalid tiling")
    return sum(labels), basis, occ


def get_cells(path):
    require(sha256(path.read_bytes()).hexdigest() == SOURCE, "unexpected dataset")
    cells = {}
    with ZipFile(path) as f:
        data = f.read("ba10-18.xyz").decode().strip().split("\n\n")
    for block in data:
        lines = block.splitlines()
        name, family, *_ = lines[1].split()
        if lines[0] == "8" and name.startswith("AgCu-") and family == "fcc":
            key = int(name.split("-")[1])
            require(key not in cells, "duplicate")
            cells[key] = construct(lines)
    require(len(cells) == 390, "incomplete panel")
    return cells


def frames(points):
    return [
        [to_primitive([p[j] * s for j, s in zip(perm, sign)]) for p in points]
        for perm, sign in FRAMES
    ]


def site_histograms(cells):
    """One canonical word per centered shell configuration, beside count tuples."""
    packed = frames(sum(SHELLS, []))
    ball = packed[0]
    indices = [[ball.index(q) for q in f] for f in packed]
    require(len({tuple(i) for i in indices}) == 48, "incomplete point group")
    result = {(m, k): {} for k in range(1, 7) for m in ("counts", "full")}
    for n, (_, origins, occ) in cells.items():
        hist = {p: Counter() for p in result}
        for t in origins:
            w = [occ[shift(t, v)] for v in ball]
            # Full arrangements are compared under ONE frame acting on all shells.
            words = [[w[j] for j in frame] for frame in indices]
            start = 1
            counts = (w[0],)
            for k, end in enumerate((13, 19, 43, 55, 79, 87), 1):
                require(end - start == len(SHELLS[k]), "wrong shell")
                counts = counts + (sum(w[start:end]),)
                start = end
                hist["counts", k][counts] += 1
                hist["full", k][min(tuple(x[:end]) for x in words)] += 1
        for key, h in hist.items():
            result[key][n] = h
    return result


def short_masks():
    """All maximal supports in the box with diameter strictly below 2a."""
    keep = {(1 << len(BOX)) - 1}
    for i, j in combinations(range(len(BOX)), 2):
        d = sum((a - b) ** 2 for a, b in zip(BOX[i], BOX[j]))
        if d < 16:
            continue
        both = (1 << i) | (1 << j)
        bad = {s for s in keep if s & both == both}
        keep -= bad
        keep |= {s ^ (1 << k) for s in bad for k in (i, j)}
    masks = sorted(s for s in keep if not any(s != t and s & t == s for t in keep))
    require(Counter(s.bit_count() for s in masks) == {22: 32, 23: 32}, "short supports")
    return masks


def short_pairs(cells, first_shell_ties):
    """The 13-site first ball has diameter sqrt(2)a, so its ties suffice to start."""
    views = frames(BOX)
    masks = short_masks()
    words = {}
    for n in {i for pair in first_shell_ties for i in pair}:
        _, origins, occ = cells[n]
        words[n] = [
            sum(occ[shift(t, p)] << j for j, p in enumerate(v))
            for t in origins
            for v in views
        ]
    return [
        (u, v)
        for u, v in first_shell_ties
        if all(
            sorted(x & m for x in words[u]) == sorted(x & m for x in words[v])
            for m in masks
        )
    ]


def ties(hists, groups):
    buckets = defaultdict(list)
    for x, ids in groups.items():
        for n in ids:
            buckets[x, tuple(sorted(hists[n].items()))].append(n)
    return sorted(p for seq in buckets.values() for p in combinations(sorted(seq), 2))


def exact_rank(hist, pairs):
    """Sparse elimination over the rationals using primitive integral rows."""
    pivots = {}
    for i, j in pairs:
        row = hist[i].copy()
        row.subtract(hist[j])
        row = {k: s for k, s in row.items() if s}
        while row:
            key = min(row)
            if key not in pivots:
                pivots[key] = row
                break
            pivot = pivots[key]
            a, b = pivot[key], row[key]
            tmp = {
                k: a * row.get(k, 0) - b * pivot.get(k, 0)
                for k in row.keys() | pivot.keys()
            }
            d = gcd(*tmp.values()) or 1
            row = {k: s // d for k, s in tmp.items() if s}
    return len(pivots)


def winner_certificates(h, groups):
    """Construct a separating energy or a convex obstruction for each target."""
    tie = {}
    mid = {}
    rewards = {}
    exposed = []
    for ids in groups.values():
        for n in ids:
            v = h[n]
            other = [i for i in ids if i != n]
            same = [m for m in other if h[m] == v]
            if same:
                tie[n] = min(same)
                continue
            inside = [m for m in other if h[m].keys() <= v.keys()]
            means = [(a, b) for a, b in combinations(inside, 2) if h[a] + h[b] == v + v]
            if means:
                mid[n] = min(means)
                continue
            reward = None
            if inside:
                # The following construction suffices here. Failure to find it
                # would leave the case open and must not count as an obstruction.
                good = [w for w in v if all(v[w] > h[m][w] for m in inside)]
                require(good, "no simple witness")
                reward = min(good)
                rewards[n] = "".join(map(str, reward))

            def cost(q):
                return 9 * sum(s for word, s in q.items() if word not in v) - q[reward]

            require(all(cost(h[m]) > cost(v) for m in other), "not a strict winner")
            exposed.append(n)
    require(len(exposed) + len(tie) + len(mid) == 390, "unclassified target")
    return dict(
        strict_count=len(exposed),
        tied_targets=tie,
        midpoint_targets=mid,
        rewarded_words=rewards,
        strict_targets=sorted(exposed),
    )


def period_orbits():
    """All signed-permutation orbits of FCC displacements modulo 8 FCC."""
    remaining = set(product(range(8), repeat=3))
    orbits = []
    while remaining:
        point = min(remaining)
        xyz = tuple(sum(point) - x for x in point)
        orbit = sorted({f[0] for f in frames([xyz])})
        require(set(orbit) <= remaining, "orbit overlap")
        orbits.append(orbit)
        remaining.difference_update(orbit)
    require(len(orbits) == 29 and sum(map(len, orbits)) == 512, "period orbits")
    return orbits


def radial_refinement(cells, groups, basis, original):
    """Bracket any distance-only scalar message depth by two finite refinements.

    Per outgoing edge, a node receives only a neighbor state and a distance.
    All periodic images of the neighbor count, with their multiplicity.
    One exact update stores the old state and a separate multiset per edge type.
    """
    orbits = period_orbits()
    # For fixed metric a Euclidean shell is a multiset union of these orbits
    # after reduction. The orbit update contains at least the radial information.
    local = [[to_primitive(v) for v in layer] for layer in SHELLS[1:3]]
    transitions = {}
    initial = {}
    for n, (_, origins, occ) in cells.items():
        initial[n] = [occ[t] for t in origins]

        # Matching the occupations on all quotient sites recovers each
        # translation class because these cells have primitive period eight.
        def trace(p):
            return tuple(occ[shift(t, p)] for t in origins)

        index = {trace(p): i for i, p in enumerate(origins)}
        require(len(index) == 8, "not primitive")
        owner = {p: index[trace(p)] for p in occ}
        steps = [[owner[shift(t, q)] for q in origins] for t in origins]

        def graph(bins):
            return [
                [[steps[i][owner[v]] for v in bucket] for bucket in bins]
                for i in range(8)
            ]

        transitions[n] = (graph(local), graph(orbits))

    def refine(k):
        colors = initial
        previous = 2
        rows = []
        for depth in range(1, 10):
            names = {}
            updated = {}
            for n, labels in sorted(colors.items()):
                updated[n] = []
                for s, outgoing in zip(labels, transitions[n][k], strict=True):
                    key = (
                        s,
                        tuple(
                            tuple(sorted(labels[j] for j in targets))
                            for targets in outgoing
                        ),
                    )
                    updated[n].append(names.setdefault(key, len(names)))
            h = {n: Counter(v) for n, v in updated.items()}
            still = ties(h, groups)
            stable = len(names) == previous
            rows.append(
                dict(
                    depth=depth,
                    classes=len(names),
                    tied_pairs=still,
                    stable=stable,
                    rank_all=exact_rank(h, basis),
                    rank_24=exact_rank(h, original),
                )
            )
            if stable:
                return rows
            require(len(names) > previous, "lost node labels")
            previous = len(names)
            colors = updated
        raise ArithmeticError("no convergence")

    small = refine(0)
    upper = refine(1)
    require(
        small[-1]["tied_pairs"] == upper[-1]["tied_pairs"]
        and small[-1]["rank_all"] == upper[-1]["rank_all"],
        "different limits",
    )
    require(len(upper[-1]["tied_pairs"]) == 22, "unexpected stable count")
    return dict(orbit_sizes=list(map(len, orbits)), two_shells=small, orbit_bound=upper)


def main(path):
    cells = get_cells(path)
    groups = defaultdict(list)
    for n, (cu, _, _) in sorted(cells.items()):
        groups[cu].append(n)
    comparisons = sum(comb(len(ids), 2) for ids in groups.values())
    # At most 390-7 independent gaps. All differences are linear combinations
    # of these within-composition differences to one reference per group.
    basis = [(n, g[0]) for g in groups.values() for n in g[1:]]
    require(len(basis) == 383 and comparisons == 13783, "wrong groups")
    hist = site_histograms(cells)
    original = short_pairs(cells, ties(hist["full", 1], groups))
    require(
        len(original) == 24 and len({i for p in original for i in p}) == 48,
        "diameter panel",
    )
    rows = []
    for (inputs, k), h in hist.items():
        tied = ties(h, groups)
        split = [p for p in original if p not in tied]
        rows.append(
            dict(
                inputs=inputs,
                shells=k,
                radius_squared_over_a_squared=str(Q(k, 2)),
                remaining_ties=len(tied),
                resolved_among_24=len(split),
                rank_24=exact_rank(h, original),
                rank_all=exact_rank(h, basis),
                tied_pairs=tied,
                resolved_pairs=split,
            )
        )
    certify = {k: winner_certificates(hist["full", k], groups) for k in (1, 2, 3)}
    radial = radial_refinement(cells, groups, basis, original)
    require(
        radial["orbit_bound"][0]["rank_all"] == rows[10]["rank_all"]
        and radial["orbit_bound"][0]["tied_pairs"] == rows[10]["tied_pairs"],
        "inconclusive radial bounds",
    )
    require(set(original).isdisjoint(rows[10]["tied_pairs"]), "overlapping panels")
    return dict(
        source_sha256=SOURCE,
        cells=len(cells),
        comparisons=comparisons,
        original_below_2a=original,
        shared_site_function=rows,
        within_composition_winners=certify,
        distance_refinement=radial,
    )


if __name__ == "__main__":
    if len(argv) != 2:
        raise SystemExit("usage: python3 -I -B site_panel.py ba10-18.zip")
    print(json.dumps(main(Path(argv[1])), indent=2))
