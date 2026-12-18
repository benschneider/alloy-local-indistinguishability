"""Check the chain between printed masks, archived cells and reciprocal sampling.

Run with Python 3.11+ and the path to the v1.0.0 release root.
No imports from the verification package. Does not perform electronic calculations.
"""

from collections import Counter
from decimal import Decimal as D
from itertools import product
import sys
import json
from pathlib import Path
from fractions import Fraction as F

if not __debug__:
    raise SystemExit("Run with assertions enabled")
root = Path(sys.argv[1])
source = json.loads((root / "data/inputs.json").read_text())
e = json.loads((root / "data/electronic.json").read_text(), parse_float=D)


def add(a, b):
    return tuple(i + j for i, j in zip(a, b, strict=True))


def mul(a, mat):
    return tuple(sum(i * j for i, j in zip(a, col, strict=True)) for col in zip(*mat))


def cart(u):
    return tuple(sum(u) - x for x in u)


def matcart(T):
    return tuple(map(cart, T))


def cross(a, b):
    return tuple(a[i - 2] * b[i - 1] - a[i - 1] * b[i - 2] for i in range(3))


def dot(a, b):
    return sum(i * j for i, j in zip(a, b, strict=True))


def quotient(T):
    a, b, c = T
    co = (cross(b, c), cross(c, a), cross(a, b))
    vol = abs(dot(a, co[0]))
    assert vol != 0
    return vol // 2, lambda p: tuple(dot(p, v) % vol for v in co)


box = [p for p in product(range(4), repeat=3) if not sum(p) % 2]
torus = [p for p in product(range(8), repeat=3) if not sum(p) % 2]


def get_occ(cell, mask, pos):
    n, key = quotient(cell)
    lookup = {key(a): (mask >> i) & 1 for i, a in enumerate(pos)}
    assert len(lookup) == n == len(pos)
    return lambda p: lookup[key(p)]


def printed(name):
    if name == "A":
        return get_occ(((4, 0, 0), (2, 4, 0), (2, 0, 4)), 331092987, box)
    return get_occ(((4, 0, 0), (2, 4, 2), (0, 0, 4)), 331092987, box)


def from_hnf(
    h, mask, origin=(0, 0, 0), rot=((1, 0, 0), (0, 1, 0), (0, 0, 1)), direct=None
):
    sites = [
        mul(cart(tuple(i - j for i, j in zip(p, origin))), rot)
        for p in product(*(range(h[i][i]) for i in range(3)))
    ]
    if direct is None:
        direct = h
    fixed = matcart(direct)
    n, key = quotient(fixed)
    assert all(key(mul(row, rot)) == key((0, 0, 0)) for row in matcart(h))
    return get_occ(fixed, mask, sites)


common = ((8, 0, 0), (0, 4, 4), (0, 4, -4))
assert quotient(common)[0] == 128
all_cells = {k: printed(k) for k in "AB"}
for name in "AB":
    h, mask, origin, rot = e["orders"][name]
    sc = e["direct"][name]
    occ = from_hnf(h, mask, origin, rot, sc)
    # Link the explicit run input to the HNF, then to the printed occupations.
    atoms = source["cells"][name]["atoms"]

    def xyz(r):
        q = tuple(round(float(x) * 2 / float(e["a_ang"])) for x in r)
        assert all(abs(k * float(e["a_ang"]) / 2 - x) < 1e-12 for k, x in zip(q, r))
        return q

    assert matcart(sc) == tuple(map(xyz, atoms["cell_ang"]))
    positions = list(map(xyz, atoms["positions_ang"]))
    _, key = quotient(matcart(sc))
    assert len({key(x) for x in positions}) == len(positions) == 32
    assert all(
        sum(x) % 2 == 0 and z == ("Cu" if occ(x) else "Ag")
        for x, z in zip(positions, atoms["species"], strict=True)
    )
    assert all(occ(add(p, x)) == occ(p) for x in common for p in torus)
    frames = [
        t
        for t in torus
        if all(occ(add(mul(p, rot), t)) == all_cells[name](p) for p in torus)
    ]
    assert len(frames) == 8
    print(
        name,
        "archive matches rotated printed mask, example shift",
        frames[0],
        "in half-edges. Common cell has 128 sites.",
    )
for name, h, m in [
    ("C16", ((1, 1, 1), (0, 4, 0), (0, 0, 4)), 42421),
    ("L2", ((1, 0, 0), (0, 1, 1), (0, 0, 2)), 1),
    ("R8", ((2, 0, 0), (0, 2, 0), (0, 0, 2)), 61),
]:
    all_cells[name] = from_hnf(h, m)
for name, occ in all_cells.items():
    n6 = Counter(
        (
            occ(p),
            sum(
                occ(add(p, tuple(s * (i == j) for i in range(3))))
                for j in range(3)
                for s in (-2, 2)
            ),
        )
        for p in torus
    )
    p8 = F(
        sum(
            1 if occ(p) == occ(add(p, tuple(4 * (i == j) for i in range(3)))) else -1
            for j in range(3)
            for p in torus
        ),
        3 * len(torus),
    )
    q = F(8 * n6[0, 5], len(torus))
    assert q == int(name == "A")
    assert p8 == dict(A=F(2, 3), B=F(3, 4)).get(name, 1)
    if name in "AB":
        assert n6[1, 6] + n6[0, 6] == 8 * (2 if name == "A" else 4)
    print(name, "p8", p8, "Ag detector", q)
for mesh, base in [
    ("h8", (0, 1, 1)),
    ("g8", (0, 0, 0)),
    ("h12", (1, 1, 0)),
    ("g12", (0, 0, 0)),
]:
    n = int(mesh[1:])
    shifts = [base]
    if n == 12:
        shifts.append((base[0], 1 - base[1], 1 - base[2]))
    pts = set(
        tuple((2 * i + j) % (2 * n) for i, j in zip(p, off))
        for p in product(range(n), repeat=3)
        for off in shifts
    )
    for name, sc in e["direct"].items():
        folded = Counter(tuple(dot(k, r) % (2 * n) for r in sc) for k in pts)
        assert set(folded.values()) == {32} and len(folded) == (16 if n == 8 else 108)
        gr = source["cells"][name]["meshes"][mesh]
        den = source["denominator"]
        assert den % (2 * n) == 0
        assert {tuple(x * (den // (2 * n)) for x in k) for k in folded} == {
            tuple(x % den for x in k) for k in gr["full"]
        }
        kernel = [
            k
            for k in product(range(2 * n), repeat=3)
            if all(dot(k, r) % (2 * n) == 0 for r in sc)
        ]
        assert len(kernel) == 32
        assert all(
            tuple((x + y) % (2 * n) for x, y in zip(k, p)) in pts
            for k in kernel
            for p in pts
        )
    print(
        mesh, len(pts), "parent points, 32 lifts for each folded point in both cells."
    )
assert sum(r["scf"] for r in e["rows"]) == 170
for group in e["settings"]:
    rows = {r["id"]: r for r in e["rows"] if r["setting"] == group}
    print(
        group,
        "E, F (meV/atom)",
        *[
            f"{(rows['B'][key] - rows['A'][key]) * 1000 / 32:.6f}"
            for key in ("energy_ev", "free_ev")
        ],
    )

# The displayed eV entries are rounded. Use all stored digits for Table III.
pairs = {(r["setting"], r["id"]): r for r in e["rows"]}
for g, gap, f in [
    ("h8", "-0.340878", "-0.333217"),
    ("g8", "-0.263026", "-0.267773"),
    ("h12", "-0.380109", "-0.371126"),
    ("g12", "-0.343341", "-0.339054"),
    ("wh12", "-0.371614", "-0.364455"),
    ("ch12", "-0.253452", "-0.244538"),
]:
    for key, expect in [("energy_ev", gap), ("free_ev", f)]:
        diff = (pairs[g, "B"][key] - pairs[g, "A"][key]) * 1000 / 32
        assert round(diff, 6) == D(expect)
