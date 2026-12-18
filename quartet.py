"""Exact four-cell counterexample. Python 3.11+, independent of any fit.

Pass the original BA10-18 ZIP to also verify the four modular descriptions
against all 40 deposited cells and evaluate the published gap differences.
"""

from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
from math import prod
from pathlib import Path
import json
import sys
from zipfile import ZipFile

IDS = (439, 548, 443, 550)
SHA = "4a262d0f70a0397dd2cc412ca721216c4c27ce708a1d57b85927e3a869c5d828"


def residue(n, xyz):
    # xyz = (j+k,i+k,i+j) in conventional half-edges.
    if sum(xyz) % 2:
        raise ValueError("off the parent lattice")
    i, j, k = (sum(xyz) // 2 - x for x in xyz)
    if n == 439:
        return (i - 3 * j) % 8
    if n == 548:
        return (i + j) % 4, j % 2
    if n == 443:
        return (i + 4 * j + 5 * k) % 8
    if n == 550:
        return (i + k) % 4, (j + k) % 2
    raise ValueError(n)


def label(n, xyz):
    r = residue(n, xyz)
    if n in (439, 443):
        return r in (6, 7)
    return r[1] == 1 and (r[0] < 2 if n == 548 else r[0] >= 2)


def check_archive(path):
    if sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("unexpected BA10-18 archive")
    with ZipFile(path) as z:
        data = z.read("ba10-18.xyz").decode().strip().split("\n\n")
    table = defaultdict(dict)
    for block in data:
        rows = block.splitlines()
        name, family, _, energy = rows[1].split()
        pair, index = name.split("-")
        n = int(index)
        if n not in IDS:
            continue
        if family != "fcc" or int(rows[0]) != 8 or n in table[pair]:
            raise ValueError(name)
        raw = [[Fraction(x) for x in r.split()[-3:]] for r in rows[2:]]
        half = min(abs(x) for v in raw for x in v if x)
        grid = [tuple(int(x / half) for x in v) for v in raw]
        if any(x != half * i for v, t in zip(raw, grid) for x, i in zip(v, t)):
            raise ValueError("nonintegral coordinates")
        sites, cell = grid[:8], grid[8:]
        a, b, c = cell
        det = sum(a[i] * (b[i - 2] * c[i - 1] - b[i - 1] * c[i - 2]) for i in range(3))
        if abs(det) != 16 or any(residue(n, q) != residue(n, (0, 0, 0)) for q in cell):
            raise ValueError("wrong period lattice")
        if len({residue(n, q) for q in sites}) != 8:
            raise ValueError("incomplete quotient")
        for q, row in zip(sites, rows[2:10]):
            if label(n, q) != pair.endswith(row.split()[0]):
                raise ValueError("wrong species")
        table[pair][n] = (Fraction(energy) * 125, 2 * half)
    if len(table) != 10:
        raise ValueError("incomplete alloy list")
    result = {}
    for pair, records in table.items():
        if len(set(h for v, h in records.values())) != 1:
            raise ValueError("different metric within alloy")
        a, b, c, d = (records[i][0] for i in IDS)
        result[pair] = dict(
            a_ang=float(records[439][1]),
            gap1=float(a - b),
            gap2=float(c - d),
            lower_bound=float(abs(a - b - c + d) / 2),
        )
    return result


def origins(n):
    # One representative per residue. Replacing any by a congruent point
    # changes none of the products.
    sites = [(j + k, i + k, i + j) for i, j, k in product(range(8), repeat=3)]
    representatives = {residue(n, p): p for p in sites}
    if len(representatives) != 8:
        raise ArithmeticError(n)
    return tuple(representatives.values())


def moment(n, shape):
    shifts = origins(n)
    total = 0
    for perm in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            for t in shifts:
                total += prod(
                    2 * label(n, tuple(t[i] + signs[i] * p[perm[i]] for i in range(3)))
                    - 1
                    for p in shape
                )
    return Fraction(total, 384)


def check_moments():
    from survey import BOX, patches

    # This calculation uses only the four residue maps, independently of
    # the archive reader and lattice reduction in survey.py.
    projections = []
    for n in IDS:
        shifts = origins(n)
        words = []
        for perm in permutations(range(3)):
            for signs in product((-1, 1), repeat=3):
                for shift in shifts:
                    word = 0
                    for k, p in enumerate(BOX):
                        if label(
                            n, tuple(shift[u] + signs[u] * p[perm[u]] for u in range(3))
                        ):
                            word |= 1 << k
                    words.append(word)
        projections.append(words)
    for mask in patches():
        u, v, w, x = [sorted(m & mask for m in law) for law in projections]
        if u != v or w != x:
            raise ArithmeticError("short words do not agree")

    ends = [(0, 0, 0), (4, 0, 0)]
    thirds = set()
    for t in product(range(-4, 5), repeat=3):
        if sum(t) % 2 == 0 and all(
            0 < sum((u - v) ** 2 for u, v in zip(t, p)) <= 16 for p in ends
        ):
            x, y, z = t
            thirds.add((min(x, 4 - x), *sorted((abs(y), abs(z)))))
    if len(thirds) != 7:
        raise ArithmeticError("unexpected triangle orbits")
    result = []
    for extra in [[], *([t] for t in sorted(thirds)), [(1, 0, 1), (1, 0, -1)]]:
        a, b, c, d = [moment(n, ends + extra) for n in IDS]
        if (a - b != c - d) != (len(extra) == 2):
            raise ArithmeticError(extra)
        expected = (
            (Fraction(-1, 3), Fraction(-1, 3))
            if not extra
            else (
                (0, Fraction(-1, 3))
                if len(extra) == 2
                else (Fraction(1, 6) if extra[0][0] == 1 else Fraction(1, 3),) * 2
            )
        )
        if (a - b, c - d) != expected:
            raise ArithmeticError("wrong contrasts")
        result.append(
            dict(
                extra=extra,
                moments=list(map(str, [a, b, c, d])),
                contrasts=list(map(str, (a - b, c - d))),
            )
        )
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            check_archive(Path(sys.argv[1])) if len(sys.argv) > 1 else check_moments(),
            indent=2,
        )
    )
