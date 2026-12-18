"""Exact oriented word laws, diffraction and conditional field scales.

All lengths use a/2. A Cu occupation is 1, Ag is 0. Nothing here assigns
a magnetic moment to an occupation or launches an electronic calculation.
"""

from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations, permutations, product
from math import pi, sqrt
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
FCC = HERE / "data"
MASK = 331092987
ORIGIN = (0, 0, 0)
AXES = range(3)
BOX = tuple(p for p in product(range(4), repeat=3) if sum(p) % 2 == 0)
SUPER = tuple(p for p in product(range(8), repeat=3) if sum(p) % 2 == 0)
GROUP = tuple(product(permutations(AXES), product((-1, 1), repeat=3)))
MU0 = 1.25663706127e-6  # N/A², CODATA 2022 central value
MEV = 1.602176634e-22  # joules in one meV, exact


def require(test, reason):
    if not test:
        raise ValueError(reason)


def load(name):
    return json.loads((FCC / name).read_text())


def add(a, b):
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def dist(a, b=ORIGIN):
    return sum((x - y) ** 2 for x, y in zip(a, b, strict=True))


def transform(g, p):
    order, signs = g
    return tuple(signs[i] * p[order[i]] for i in AXES)


def occupation(c, p):
    """Fold into the common block, including translations through its faces."""
    x, y, z = p
    if c == "A":
        x -= 2 * (y // 4 + z // 4)
    elif c == "B":
        x -= 2 * (y // 4)
        z -= 2 * (y // 4)
    else:
        raise ValueError(c)
    return MASK >> (8 * (x % 4) + 2 * (y % 4) + (z % 4) // 2) & 1


def hnf(cell, p):
    """Independent primitive-coordinate indexing of the archived witness."""
    x, y, z = (sum(p) // 2 - v for v in p)
    (a, b, c), (_, d, e), (_, _, f) = cell["hnf"]
    u, x = divmod(x, a)
    v, y = divmod(y - b * u, d)
    z = (z - c * u - e * v) % f
    return cell["mask"] >> ((x * d + y) * f + z) & 1


@cache
def frame(c, axis):
    # Apply to laboratory coordinates before the native occupancy lookup.
    native = 0 if c == "A" else 1
    return next(g for g in GROUP if g[0][native] == axis)


def variants():
    witnesses = load("orders.json")
    result = {}
    classes = set()
    for c, key, offset in (("A", "record", ORIGIN), ("B", "alternate", (0, 0, 2))):
        cell = witnesses[key]
        for p in SUPER:
            require(occupation(c, p) == hnf(cell, add(p, offset)), "HNF mismatch")
        require(sum(occupation(c, p) for p in BOX) == 18, "composition")
        periods = []
        for i in AXES:
            periods.append(
                next(
                    n
                    for n in (2, 4, 6, 8)
                    if all(
                        occupation(c, p)
                        == occupation(c, add(p, tuple(n * (j == i) for j in AXES)))
                        for p in SUPER
                    )
                )
            )
        by_axis = {}
        for i in AXES:
            words = {
                bytes(occupation(c, add(t, transform(frame(c, i), p))) for p in SUPER)
                for t in BOX
            }
            require(len(words) == 32 and not (classes & words), "coincident variants")
            by_axis[i] = words
            classes |= words
        for g in GROUP:
            word = bytes(occupation(c, transform(g, p)) for p in SUPER)
            require(
                word in by_axis[g[0][0 if c == "A" else 1]],
                "unexpected point operation",
            )
        # Every rotated/translated four-wide contiguous box is a transversal.
        # Differences between the 32 even (or odd) representatives cannot be periods.
        for parity in (0, 1):
            block = [p for p in product(range(4), repeat=3) if sum(p) % 2 == parity]
            diffs = {
                tuple(x - y for x, y in zip(p, q)) for p, q in combinations(block, 2)
            }
            require(
                all(
                    any(occupation(c, t) != occupation(c, add(t, d)) for t in BOX)
                    for d in diffs
                ),
                "repeated representative",
            )
        result[c] = {
            "native_axial_periods": periods,
            "axes": len(by_axis),
            "point_group_order": len(GROUP) // len(by_axis),
        }
    require(len(classes) == 192, "wrong degeneracy")
    return result


def law(c, i, shape):
    local = [transform(frame(c, i), p) for p in shape]
    return Counter(
        sum(occupation(c, add(p, t)) << k for k, p in enumerate(local)) for t in BOX
    )


def corr(c, i, shape):
    return F(
        sum(
            n * (-1) ** (len(shape) - w.bit_count())
            for w, n in law(c, i, shape).items()
        ),
        32,
    )


def supports(points, cap, maximal):
    """Enumerate cliques, optionally just maximal cliques, in the distance graph."""
    adj = {p: {q for q in points if 0 < dist(p, q) <= cap} for p in points}

    def descend(shape, live, seen):
        if not maximal or not (live or seen):
            yield shape
        if not live:
            return
        choices = live
        if maximal:
            pivot = max(live | seen, key=lambda u: len(live & adj[u]))
            choices = live - adj[pivot]
        for p in sorted(choices):
            yield from descend(shape + (p,), live & adj[p], seen & adj[p])
            live.remove(p)
            seen.add(p)

    yield from descend((), set(points), set())


def local_laws():
    # An arbitrary motif of diameter < 2a fits in one four-wide box.
    # A reflected coordinate lets either cube parity use the same BOX.
    full = {c: [law(c, i, BOX) for i in AXES] for c in "AB"}
    sizes = Counter()
    for shape in supports(BOX, 14, maximal=True):
        retain = sum(1 << BOX.index(p) for p in shape)

        def projected(c):
            result = Counter()
            for table in full[c]:
                for word, n in table.items():
                    result[word & retain] += n
            return result

        require(projected("A") == projected("B"), "distinguished by a cubic term")
        sizes[len(shape)] += 1
    require(sizes == {22: 32, 23: 32}, "incomplete cubic scan")

    # All labeled subsets containing the origin, no cubic average.
    points = [
        p
        for p in product(range(-2, 3), repeat=3)
        if sum(p) % 2 == 0 and 0 < dist(p) <= 4
    ]
    counts, tests, nearest = Counter(), 0, 0
    for tail in supports(points, 4, maximal=False):
        shape = (ORIGIN, *tail)
        counts[len(shape)] += 1
        a, b = ([law(c, i, shape) for i in AXES] for c in "AB")
        for i in AXES:
            j, k = [axis for axis in AXES if axis != i]
            require(a[i] + a[i] == b[j] + b[k], "midpoint law")
            tests += 1 << len(shape)  # absent words have zero on both sides
        if all(dist(x, y) <= 2 for x, y in combinations(shape, 2)):
            require(all(h == a[0] for h in a + b), "different nearest-neighbor law")
            nearest += 1
    require(
        (nearest, sum(counts.values()), tests) == (45, 183, 8958),
        "incomplete oriented scan",
    )
    return {
        "cubic_maximal_sets_by_size": dict(sorted(sizes.items())),
        "nearest_anchored": nearest,
        "oriented_by_size": dict(sorted(counts.items())),
        "word_identities": tests,
    }


def coefficients():
    edges = [(ORIGIN, tuple(2 * (j == i) for j in AXES)) for i in AXES]
    raw = (ORIGIN, (2, 1, 1), (2, 1, -1))
    triangles = {tuple(sorted(transform(g, p) for p in raw[1:])) for g in GROUP}
    shapes = [[(ORIGIN, p, q) for p, q in triangles if abs(p[i]) == 2] for i in AXES]
    require(list(map(len, shapes)) == [8, 8, 8], "triangle multiplicities")
    out = {}
    for c in "AB":
        pc, tc = [], []
        for i in AXES:
            pair = [corr(c, i, m) for m in edges]
            tri = [sum(corr(c, i, m) for m in axis) / len(axis) for axis in shapes]
            require(
                pair
                == [
                    F(3 + (j == i), 8) if c == "A" else F(2 - (j == i), 4) for j in AXES
                ],
                "pair",
            )
            require(
                tri == [F(7 - 3 * (j == i), 16) if c == "A" else F(3, 8) for j in AXES],
                "triangle",
            )
            pc.append(list(map(str, pair)))
            tc.append(list(map(str, tri)))
        p8 = sum(corr(c, 0, (ORIGIN, add(p, p))) for _, p in edges) / 3
        require(p8 == (F(2, 3) if c == "A" else F(3, 4)), "shell eight")
        out[c] = {
            "pair": pc,
            "triangle": tc,
            "single_triangle": [str(corr(c, i, raw)) for i in AXES],
            "p8": str(p8),
        }
    return out


def structure_power(c, h):
    """Return rational and sqrt(2) parts of |F_Cu/8|² from the 256-site box."""
    counts = Counter(
        sum(x * y for x, y in zip(p, h)) % 8 for p in SUPER if occupation(c, p)
    )
    # zeta_8**4 = -1 and zeta_8 + conjugate(zeta_8) = sqrt(2).
    coeff = [F(counts[i] - counts[i + 4], 8) for i in range(4)]
    a, b, d, e = coeff
    return sum(x * x for x in coeff), a * b + b * d + d * e - a * e


def diffraction(edge):
    # Include both Friedel partners, strip the form-factor contrast.
    rows = []
    for n in range(1, 17):
        directions = [h for h in product(range(-4, 5), repeat=3) if dist(h) == n]
        row = {"n": n, "Q_inv_angstrom": 2 * pi * sqrt(n) / (4 * edge)}
        for c in "AB":
            values = [structure_power(c, h) for h in directions]
            a = sum(v[0] for v in values)
            b = sum(v[1] for v in values)
            require(int(a) == a and int(b) == b, "irrational basis")
            row[c] = {
                "nonzero": sum(v != (0, 0) for v in values),
                "coefficients": [int(a), int(b)],
            }
        if row["A"]["nonzero"] or row["B"]["nonzero"]:
            rows.append(row)
    require([row["n"] for row in rows] == [5, 8, 12, 13, 14, 16], "reflection list")
    return rows


def gaps():
    rows = load("electronic.json")["rows"]
    from refit import candidates, KEYS, dot

    model = load("hamiltonian.json")
    beta = list(map(F, model["polynomial"] + [model["couplings"][k] for k in KEYS]))
    b, c, d, _, _ = candidates()
    c16, domain = [1000 * (dot(v, beta) - dot(b, beta)) for v in (c, d)]
    energies = {(r["setting"], r["id"]): r for r in rows}
    result = {}
    for setting in ("h8", "g8", "h12", "g12", "wh12", "ch12"):

        def delta(key):
            a, b = [F(str(energies[setting, c][key])) for c in "AB"]
            return 1000 * (b - a) / 32

        gap = delta("energy_ev")
        result[setting] = {
            "gap_meV": float(gap),
            "free_gap_meV": float(delta("free_ev")),
            "pair_C16_meV": float(c16 + 3 * gap),
            "pair_D_meV": float(domain + 3 * gap),
            "penalty_C16_meV": float(c16),
            "penalty_D_meV": float(domain),
        }
    return result


def magnetic_scale(volume, primary):
    # Leading reversible induced-moment bias for prescribed mu0*H, SI.
    coeff = volume * 1e-30 / (2 * MU0 * MEV)
    return {
        "volume_ang3": volume,
        "meV_per_atom_per_T2_per_unit_chi": coeff,
        "chi_A_minus_B_times_rms_T2_to_cancel": -primary / coeff,
        "illustrations": [
            {
                "rms_T": t,
                "abs_shift_meV_at_abs_contrast_1e-5": coeff * 1e-5 * t * t,
                "required_chi_A_minus_B": -primary / (coeff * t * t),
            }
            for t in (1, 10, 45)
        ],
    }


def score(couplings, fractions, pair_price, triangle_price):
    """Evaluate the oriented Hamiltonian directly from the motif averages."""
    require(
        len(fractions) == 3 and sum(fractions) == 1 and min(fractions) >= 0,
        "invalid field powers",
    )
    u = [s - F(1, 3) for s in fractions]
    return {
        c: [
            sum(
                u[axis]
                * (
                    pair_price * F(table["pair"][i][axis])
                    + triangle_price * F(table["triangle"][i][axis])
                )
                for axis in AXES
            )
            for i in AXES
        ]
        for c, table in couplings.items()
    }


def drive(couplings):
    # Equal RMS. The ratio and example strength are explicit model choices.
    strength = F(6, 10**6)  # meV/atom
    rows = []
    for numerator in range(25):
        p = F(numerator, 24)
        fractions = (p, (1 - p) / 2, (1 - p) / 2)
        energy = score(couplings, fractions, strength, -2 * strength / 3)
        delta = min(energy["B"]) - min(energy["A"])
        require(delta == strength * (1 - 3 * p) / 24, "inconsistent axial gap")
        rows.append(
            {
                "x_power": str(p),
                "delta_meV": str(delta),
                "minimizers": [
                    c + axis
                    for c in "AB"
                    for axis, e in zip("xyz", energy[c])
                    if e == min(min(v) for v in energy.values())
                ],
            }
        )
    return {
        "lambda_meV": str(strength),
        "oscillation_bound_meV": str(strength * F(40, 9)),
        "scan": rows,
    }


def tensor_basis(averages):
    """Map four allowed local tensors to (mean A, mean B, anisotropy A, anisotropy B).

    Means are trace/3 and anisotropies are parallel minus transverse.
    Columns are I, traceless C, traceless T and (p8 - 3/4) I. All entries
    are computed from the geometric observations, with no fitted response.
    """

    def anisotropy(c, key):
        x, y, z = map(F, averages[c][key][0])
        require(y == z, "transverse values disagree")
        return x - y

    return [[1, 0, 0, F(averages[c]["p8"]) - F(3, 4)] for c in "AB"] + [
        [0, anisotropy(c, "pair"), anisotropy(c, "triangle"), 0] for c in "AB"
    ]


def invert_tensor(mean_a, mean_b, anis_a, anis_b):
    """One exact representation of four supplied response components."""
    return (
        mean_b,
        -4 * anis_b,
        -F(8, 3) * (2 * anis_a + anis_b),
        12 * (mean_b - mean_a),
    )


def tensor_dimensions(averages):
    matrix = tensor_basis(averages)
    # The four unit response targets span the entire tetragonal response space.
    # An inverse precludes dependence of any prefix of the ordered columns.
    for j in range(4):
        target = [F(i == j) for i in range(4)]
        coeff = invert_tensor(*target)
        got = [sum(a * b for a, b in zip(row, coeff, strict=True)) for row in matrix]
        require(got == target, "response basis is singular or inverse is incorrect")
    return {
        "columns": [
            "identity",
            "pair_traceless",
            "triangle_traceless",
            "shell8_centered",
        ],
        "rows": ["mean_A", "mean_B", "anisotropy_A", "anisotropy_B"],
        "matrix": [list(map(str, row)) for row in matrix],
        "dimension_by_squared_diameter": {"0": 1, "4": 2, "6": 3, "16": 4},
    }


def run():
    pre = load("electronic.json")
    electronic = gaps()
    tensors = coefficients()
    return {
        "variants": variants(),
        "local_laws": local_laws(),
        "correlations": tensors,
        "response_space": tensor_dimensions(tensors),
        "diffraction": diffraction(pre["a_ang"]),
        "electronic": electronic,
        "scale": magnetic_scale(
            pre["volume_ang3_per_atom"], electronic["h12"]["gap_meV"]
        ),
        "illustrative_model": drive(tensors),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
