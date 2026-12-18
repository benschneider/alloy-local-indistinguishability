"""All-range obstruction in two AgCu cells. Standard Python 3.11+.

python3 -I -B tetrahedron.py [ba10-18.zip]
Without an archive, confirm the proof using the two printed 32-site words.
With the archive, also reconstruct the words from the original Cartesian data.
The six residue orbits cover every lattice displacement, with no radial truncation.
"""

from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
from sys import argv
from zipfile import ZipFile

SOURCE = "4a262d0f70a0397dd2cc412ca721216c4c27ce708a1d57b85927e3a869c5d828"
PLANES = {
    566: ("01011010", "10010110", "10100101", "10010110"),
    567: ("01101010", "10010101", "10010101", "01101010"),
}
# In increasing z, then y, then x, skipping odd sums.
GRID = [(x, y, z) for z, y, x in product(range(4), repeat=3) if (x + y + z) % 2 == 0]
TETRA = ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0))
CLASSES = (0, 2, 4, 6)
FRAMES = tuple(product(permutations(range(3)), product((-1, 1), repeat=3)))


def check(ok, what):
    if not ok:
        raise ArithmeticError(what)


def add(p, q):
    return tuple((a + b) % 4 for a, b in zip(p, q, strict=True))


def image(p, g):
    perm, sign = g
    return tuple((p[j] * s) % 4 for j, s in zip(perm, sign, strict=True))


def orbit_key(p):
    return tuple(sorted(min(v, 4 - v) for v in p))


KEYS = sorted({orbit_key(p) for p in GRID})
ORBITS = {k: [p for p in GRID if orbit_key(p) == k] for k in KEYS}


def read_cells(path):
    check(sha256(path.read_bytes()).hexdigest() == SOURCE, "unexpected source")
    with ZipFile(path) as z:
        data = z.read("ba10-18.xyz").decode().strip().split("\n\n")
    energies = {}
    for block in data:
        lines = block.splitlines()
        name, family, total, formation = lines[1].split()
        if name not in ("AgCu-566", "AgCu-567"):
            continue
        n = int(name.split("-")[1])
        check(n not in energies and lines[0] == "8" and family == "fcc", "identity")
        raw = [[F(x) / F("1.89") for x in line.split()[-3:]] for line in lines[2:]]
        check(all(x.denominator == 1 for p in raw for x in p), "grid spacing")
        pts = [tuple(map(int, p)) for p in raw]
        check(all(sum(p) % 2 == 0 for p in pts), "FCC")
        a, b, c = pts[8:]
        det = sum(a[i] * (b[i - 2] * c[i - 1] - b[i - 1] * c[i - 2]) for i in range(3))
        check(abs(det) == 16, "cell index")
        periods = {(0, 0, 0)}
        for v in pts[8:]:
            periods = {
                add(t, tuple(i * x for x in v)) for t in periods for i in range(4)
            }
        # Four elements of the index-32 axial box per primitive site.
        # 32/4 = 8 agrees with the input index, proving that 4e_i are periods.
        check(len(periods) == 4, "unexpected box periods")
        labels = [{"Ag": 0, "Cu": 1}[line.split()[0]] for line in lines[2:10]]
        grid = {
            add(t, p): v for t in periods for p, v in zip(pts[:8], labels, strict=True)
        }
        check(set(grid) == set(GRID), "incomplete box")
        check(
            "".join(str(grid[p]) for p in GRID) == "".join(PLANES[n]), "word mismatch"
        )
        energies[n] = (F(total) * 125, F(formation) * 125)
    check(len(energies) == 2, "missing cell")
    gaps = [x - y for x, y in zip(energies[566], energies[567], strict=True)]
    check(gaps == [F("0.51825")] * 2, "label sign or normalization")
    return dict(
        formation_meV_per_atom={
            n: float(row[1]) for n, row in sorted(energies.items())
        },
        gap_566_minus_567_meV_per_atom=float(gaps[0]),
    )


def examine(n):
    site = dict(zip(GRID, map(int, "".join(PLANES[n])), strict=True))
    check(
        len({tuple(site[add(t, p)] for p in GRID) for t in GRID}) == 8,
        "primitive period",
    )
    check(
        all(site[add(t, (2, 0, 0))] == 1 - site[t] for t in GRID),
        "exchange translation",
    )

    def spin(t):
        return 2 * site[t] - 1

    pair = []
    for k, orbit in ORBITS.items():
        check({image(k, g) for g in FRAMES} == set(orbit), "orbit completeness")
        pair.append(
            F(
                sum(spin(t) * spin(add(t, q)) for t in GRID for q in orbit),
                32 * len(orbit),
            )
        )
    check(pair == [1, F(-2, 3), 0, F(1, 3), 0, 0], "pair vector")
    sites = {
        frozenset(add(t, image(p, g)) for p in TETRA) for t in GRID for g in FRAMES
    }
    check(len(sites) == 64 and all(len(v) == 4 for v in sites), "tetrahedron count")
    hist = Counter(sum(site[p] for p in motif) for motif in sites)
    check(
        hist == ({1: 32, 3: 32} if n == 566 else {0: 8, 2: 48, 4: 8}),
        "tetrahedron parity",
    )
    # Each axial second-neighbor residue occurs twice among the six actual neighbors.
    group = {t: 2 * sum(site[add(t, p)] for p in ORBITS[0, 0, 2]) for t in GRID}
    check(Counter(group.values()) == {s: 8 for s in CLASSES}, "class multiplicities")
    check(all(site[t] == int(group[t] < 4) for t in GRID), "class species")
    matrices = {}
    for k, orbit in ORBITS.items():
        rows = {}
        for t in GRID:
            obs = Counter(group[add(t, q)] for q in orbit)
            row = [obs[i] for i in CLASSES]
            check(rows.setdefault(group[t], row) == row, "unstable grouping")
        matrices["".join(map(str, k))] = [rows[i] for i in CLASSES]
    directional = F(sum(spin(t) * spin(add(t, (1, 1, 0))) for t in GRID), len(GRID))
    return dict(
        planes=PLANES[n],
        tetrahedra_by_Cu_count=[hist[i] for i in range(5)],
        pair_products=list(map(str, pair)),
        pinned_110=str(directional),
    ), matrices


def main(path):
    fields = {}
    common = None
    for n in PLANES:
        fields[n], matrix = examine(n)
        if common is None:
            common = matrix
        check(common == matrix, "different orbit transition counts")
    check(
        [fields[i]["pinned_110"] for i in PLANES] == ["1", "0"], "directional control"
    )
    result = dict(
        cell=fields,
        orbit_names=list(common),
        row_column_n2=CLASSES,
        transition_counts=common,
    )
    if path is not None:
        result.update(source_sha256=SOURCE, archive=read_cells(path))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if len(argv) > 2:
        raise SystemExit("usage: python3 -I -B tetrahedron.py [ba10-18.zip]")
    main(Path(argv[1]) if len(argv) == 2 else None)
