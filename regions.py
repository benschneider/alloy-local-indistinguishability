"""Solve finite necessary FCC patch constraints by natural joins."""

from collections import defaultdict
from itertools import product, permutations
from response import require
from certificates import packet

SHIFTS = tuple(p for p in product(range(-1, 2), repeat=3) if sum(x * x for x in p) == 2)
CUBE = tuple(p for p in product(range(-2, 3), repeat=3) if sum(p) % 2)
RIGID = tuple(product(permutations(range(3)), product((-1, 1), repeat=3)))


def add(p, r):
    return p[0] + r[0], p[1] + r[1], p[2] + r[2]


def turn(p, g):
    (i, j, k), (x, y, z) = g
    return p[i] * x, p[j] * y, p[k] * z


STAR = tuple(sorted({add(q, d) for q in CUBE for d in ((0, 0, 0), *SHIFTS)}))
INDEX = {p: i for i, p in enumerate(STAR)}


def remap(words, flags):
    return {sum(x for i, x in enumerate(flags) if m >> i & 1) for m in words}


def join(tiles, size):
    """Match simultaneous occupations on every shared coordinate."""
    used, rows = 0, {0}
    while tiles:
        mask = max(tiles, key=lambda k: ((k & used).bit_count(), -k.bit_count()))
        common = used & mask
        buckets = defaultdict(list)
        for w in tiles.pop(mask):
            buckets[w & common].append(w)
        rows = {x | y for x in rows for y in buckets.get(x & common, ())}
        used |= mask
    require(used == (1 << size) - 1, "unconstrained window site")
    return rows


def local(law):
    # Just two necessary patch types. A single ordering of a support
    # suffices because dropping tests only enlarges the survivor set.
    index = {p: i for i, p in enumerate(CUBE)}
    tiles = {}
    for j in (4, 5):
        points = [(b + c, a + c, a + b) for a, b, c, _ in packet("fcc")["sites"][j]]
        for motion in RIGID:
            shape = [turn(p, motion) for p in points]
            offsets = [
                range(-2 - min(axis), 3 - max(axis))
                for axis in zip(*shape, strict=True)
            ]
            for t in product(*offsets):
                if sum(t) % 2:
                    flags = [1 << index[add(p, t)] for p in shape]
                    mask = sum(flags)
                    if mask not in tiles:
                        tiles[mask] = remap(law[j], flags)
    require(len(tiles) == 40, "wrong cube placements")
    return join(tiles, len(CUBE))


def stars(law):
    small = local(law)
    tiles = {}
    for t in ((0, 0, 0), *SHIFTS):
        flags = [1 << INDEX[add(p, t)] for p in CUBE]
        tiles[sum(flags)] = remap(small, flags)
    return len(small), join(tiles, len(STAR))


def rotations(words):
    return {
        frozenset(remap(words, [1 << INDEX[turn(p, g)] for p in STAR])) for g in RIGID
    }


def occupancy(cell):
    """Use primitive coordinates in the three rows of the cell HNF."""
    (a, b, c), (p, d, e), (q, r, f) = cell["hnf"]
    require(
        p == q == r == 0 and a > 0 and 0 <= b < d and 0 <= c < f and 0 <= e < f,
        "invalid HNF",
    )
    shifts = list(product(range(a), range(d), range(f)))
    require(
        len(shifts) == cell["sites"] and 0 <= cell["mask"] < 1 << len(shifts),
        "invalid cell",
    )

    def at(i, j, k):
        p, i = divmod(i, a)
        q, j = divmod(j - b * p, d)
        return cell["mask"] >> ((i * d + j) * f + (k - p * c - q * e) % f) & 1

    return shifts, at


def primitive(p):
    x, y, z = p
    t = (x + y + z) // 2
    return t - x, t - y, t - z


def translations(cell):
    shifts, at = occupancy(cell)
    coords = [primitive((x, y, z - 1)) for x, y, z in STAR]
    words = {sum(at(*add(p, t)) << i for i, p in enumerate(coords)) for t in shifts}
    require(len(words) == len(shifts), "wrong primitive cell")
    return words
