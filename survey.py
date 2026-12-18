"""Occupation histograms from the public Cartesian cells."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, permutations, product
from pathlib import Path
from math import comb
import json
import os
from hashlib import sha256
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent / "data"
BA = Path(os.environ.get("BA10_ZIP", "ba10-18.zip"))
DIGEST = "4a262d0f70a0397dd2cc412ca721216c4c27ce708a1d57b85927e3a869c5d828"
AXES = [
    tuple(4 * sign * int(i == j) for i in range(3))
    for j in range(3)
    for sign in (-1, 1)
]


BOX = tuple(p for p in product(range(4), repeat=3) if sum(p) % 2 == 0)


def patches():
    """Maximal diameter < 2a subsets in one 4x4x4 half-edge box.

    Resolve every pair whose endpoints cannot coexist by deleting one
    endpoint or the other. Remove nonmaximal leaves after deduplication.
    """
    live = {(1 << len(BOX)) - 1}
    for i, j in combinations(range(len(BOX)), 2):
        if sum((x - y) ** 2 for x, y in zip(BOX[i], BOX[j])) < 16:
            continue
        edge = (1 << i) | (1 << j)
        split = {w for w in live if w & edge == edge}
        live -= split
        for w in split:
            live.update((w ^ (1 << i), w ^ (1 << j)))
    result = sorted(w for w in live if not any(w != v and w & v == w for v in live))
    if Counter(w.bit_count() for w in result) != {22: 32, 23: 32}:
        raise ArithmeticError("incomplete patch list")
    return result


def motif_words(key, spin, points=BOX):
    """All 48 signed permutations and 8 origins, without symmetry reduction."""
    table = {k: i for i, k in enumerate(spin)}
    shifted = [
        [spin[tuple((a + b) % 16 for a, b in zip(k, t))] > 0 for k in spin]
        for t in spin
    ]
    words = []
    radius = max(abs(x) for p in points for x in p)
    coords = {
        p: table[key(p)]
        for p in product(range(-radius, radius + 1), repeat=3)
        if sum(p) % 2 == 0
    }
    for perm in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            sites = [
                coords[tuple(p[i] * s for i, s in zip(perm, signs))] for p in points
            ]
            for basis in shifted:
                words.append(sum(1 << j for j, x in enumerate(sites) if basis[x]))
    return words


def equivalence(words, masks=None, classes=None):
    """Partition all structures by word histograms without using any energies."""
    if classes is None:
        classes = [list(words)]
    for mask in patches() if masks is None else masks:
        new = []
        for group in classes:
            partition = defaultdict(list)
            for name in group:
                counts = tuple(sorted(w & mask for w in words[name]))
                partition[counts].append(name)
            new.extend(v for v in partition.values() if len(v) > 1)
        classes = new
    return sorted([sorted(group) for group in classes])


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def cross(a, b):
    return tuple(a[i - 2] * b[i - 1] - a[i - 1] * b[i - 2] for i in range(3))


def normalized(name, basis, positions):
    """Convert a rotated or translated FCC period into exact integer cosets."""
    # For an 8-site FCC period the volume is 16 cubic half-edges.
    half = (abs(dot(basis[0], cross(*basis[1:]))) / 16) ** (1 / 3)

    def lattice(vec):
        xyz = tuple(float(x) / half for x in vec)
        ijk = tuple(map(round, xyz))
        if sum(ijk) % 2 or max(abs(x - i) for x, i in zip(xyz, ijk)) > 1e-5:
            raise ValueError(f"{name}: nonideal FCC site")
        return ijk

    a, b, c = map(lattice, basis)
    dual = [cross(b, c), cross(c, a), cross(a, b)]
    if abs(dot(a, dual[0])) != 16:
        raise ValueError(name)

    def key(r, dr=(0, 0, 0)):
        return tuple((dot(r, k) + dot(dr, k)) % 16 for k in dual)

    sites = [(lattice(v[1:]), {"Ag": -1, "Cu": 1}[v[0]]) for v in positions]
    spin = {key(x): s for x, s in sites}
    if len(spin) != 8:
        raise ValueError(name)
    return half, sites, key, spin


def geometry(block):
    rows = block.splitlines()
    name, _, _, energy = rows[1].split()
    positions = [v.split() for v in rows[2:10]]
    basis = [tuple(map(float, v.split())) for v in rows[10:]]
    return name, energy, *normalized(name, basis, positions)


def descriptors(sites, key, spin):
    pair = corner = diagonal = 0
    for r, s in sites:
        for u in AXES:
            pair += s * spin[key(r, u)]
        for u, v in combinations(AXES, 2):
            if dot(u, v) == 0:
                corner += int(spin[key(r, u)] != s and spin[key(r, v)] != s)
                diagonal += s * spin[key(r, tuple(x - y for x, y in zip(u, v)))]
    p8 = Fraction(pair, 48)
    penalty = Fraction(corner, 8)
    if penalty != 3 * (1 - 2 * p8 + Fraction(diagonal, 96)):
        raise ArithmeticError("inconsistent corner moment")
    return p8, penalty


def prototypes():
    if sha256(BA.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected dataset")
    with ZipFile(BA) as z:
        for block in z.read("ba10-18.xyz").decode().strip().split("\n\n"):
            if block.startswith("8\nAgCu-") and block.split()[2] == "fcc":
                name, _, _, sites, key, spin = geometry(block)
                yield int(name.split("-")[1]), sites, key, spin


def resolution():
    """Unordered pairs left indistinguishable as the maximum diameter grows."""
    from response import supports

    radial = [Counter() for _ in range(12)]
    vecs = [
        (p, dot(p, p) // 2)
        for p in product(range(-4, 5), repeat=3)
        if sum(p) % 2 == 0 and 0 < dot(p, p) <= 22
    ]
    words = {}
    for idx, _, key, spin in prototypes():
        words[idx] = motif_words(key, spin)
        # Count radial correlations over *all* displacements, including
        # both inequivalent cubic orbits in shell nine. Equal denominators
        # across cells allow integer numerators as the signature.
        pair = {
            t: sum(
                value * spin[tuple((x + y) % 16 for x, y in zip(r, t))]
                for r, value in spin.items()
            )
            for t in spin
        }
        sums = [sum(q > 0 for q in spin.values())] + [0] * 11
        for p, s in vecs:
            sums[s] += pair[key(p)]
        for j, counts in enumerate(radial):
            counts[tuple(sums[: j + 1])] += 1
    classes = None
    remaining = []
    for s in range(8):
        masks = [
            sum(1 << BOX.index(p) for p in motif)
            for motif in supports(BOX, 2 * s, True)
        ]
        classes = equivalence(words, masks, classes)
        remaining.append(sum(comb(len(g), 2) for g in classes))
    expected = [
        row["ids"] for row in json.loads((HERE / "pairs.json").read_bytes())["pairs"]
    ]
    if classes != sorted(expected):
        raise ArithmeticError("independent support enumerations disagree")
    # The longer-diameter histogram checks and the first separating
    # displacements are independently regenerated in cutoffs.py.
    limits = json.loads((HERE / "cutoffs.json").read_bytes())
    active = len(limits["pairs"])
    if limits["delta_p11"] == "0" or len(limits["checks"]) != 4:
        raise ArithmeticError("incomplete large-diameter tests")
    remaining.extend([active, active, active, 0])
    return dict(
        maximum_shell=list(range(12)),
        radial=[sum(comb(n, 2) for n in c.values()) for c in radial],
        complete=remaining,
    )


def catalog():
    """Group complete word distributions before reading any fitted quantity or energy."""
    words, descriptors_by_id = {}, {}
    for idx, sites, key, spin in prototypes():
        words[idx] = motif_words(key, spin)
        descriptors_by_id[idx] = (
            sum(q > 0 for q in spin.values()),
            *descriptors(sites, key, spin),
        )
    if set(words) != set(range(242, 632)):
        raise ArithmeticError("incomplete eight-site FCC catalog")
    pairs = []
    for group in equivalence(words):
        a, b = group
        n, p, l1 = descriptors_by_id[a]
        m, q, l2 = descriptors_by_id[b]
        if n != m or (p, l1) == (q, l2):
            raise ArithmeticError("missing witness for distinct cells")
        pairs.append(dict(ids=[a, b], cu=n, delta_p8=str(p - q), delta_L=str(l1 - l2)))
    if len(pairs) != 24:
        raise ArithmeticError("geometric classification changed")
    return dict(
        cells=len(words), pairs=sorted(pairs, key=lambda row: (row["cu"], row["ids"]))
    )


if __name__ == "__main__":
    import sys

    print(
        json.dumps(resolution() if "--resolution" in sys.argv else catalog(), indent=2)
    )
