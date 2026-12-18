"""Reconstruct full-zone fractional reciprocal grids. No electronic solver is run."""

from collections import Counter
from fractions import Fraction as F
from itertools import product
from response import gaps, load, require


def grids():
    plan = load("electronic.json")
    offsets = {
        "h8": [(0, 1, 1)],
        "g8": [(0, 0, 0)],
        "h12": [(1, 1, 0), (1, 0, 1)],
        "g12": [(0, 0, 0), (0, 1, 1)],
    }
    for mesh, shifts in offsets.items():
        n = int(mesh[1:])
        for name, rows in plan["direct"].items():
            raw = Counter()
            for shift in shifts:
                for u in product(range(n), repeat=3):
                    k = tuple(2 * x + s for x, s in zip(u, shift))
                    point = tuple(
                        sum(a * b for a, b in zip(r, k)) % (2 * n) for r in rows
                    )
                    raw[point] += 1
            require(
                set(raw.values()) == {32} and len(raw) == (16 if n == 8 else 108),
                "reciprocal lifts",
            )
            yield (
                name,
                mesh,
                [(tuple(F(k, 2 * n) for k in q), F(1, len(raw))) for q in sorted(raw)],
            )


def check():
    data = load("electronic.json")
    sizes = {(name, mesh): len(points) for name, mesh, points in grids()}
    rows = data["rows"]
    require(
        len(rows) == 12 and len({(r["id"], r["setting"]) for r in rows}) == 12,
        "electronic panel",
    )
    for r in rows:
        mesh, cut, width, _ = data["settings"][r["setting"]]
        require(
            (r["mesh"], r["cutoff_ev"], r["width_ev"], r["bz"])
            == (mesh, cut, width, sizes[r["id"], mesh]),
            "run settings",
        )
    for label, v in gaps().items():
        delta = v["gap_meV"]
        free = v["free_gap_meV"]
        require(delta < 0 and free < 0, "gap sign")
        print(
            label,
            "E and F gaps, C16 crossover, nonattainment sufficient threshold (meV/atom):",
            *[round(x, 9) for x in (delta, free, -v["penalty_C16_meV"] / 3, -0.25)],
        )


if __name__ == "__main__":
    import sys

    if "--points" in sys.argv:
        print("order mesh k1 k2 k3 weight")
        for name, mesh, points in grids():
            for point, weight in points:
                print(name, mesh, *point, weight)
    else:
        check()
