"""Exact ridge and weighting sensitivity from the deposited AgCu XYZ records.

The frozen objective uses binary64 coefficients. This independent regression
solves the three rational normal systems exactly, including the decimal inputs.
Only final comparisons and summary errors are rounded.
"""

from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from math import sqrt
from zipfile import ZipFile

from survey import BA, BOX, DIGEST, HERE, cross, dot

KEYS = (
    "p1",
    "p2",
    "p3",
    "p4",
    "p5",
    "p6",
    "t111",
    "t112",
    "t113",
    "t123",
    "t133",
    "t233",
    "t333",
)
SIZE = 4 + len(KEYS)


def stencils():
    pairs = [
        p
        for p in product(range(-3, 4), repeat=3)
        if sum(p) % 2 == 0 and 0 < dot(p, p) <= 12
    ]
    terms = {k: [] for k in KEYS}
    for i, p in enumerate(pairs):
        terms[f"p{dot(p, p) // 2}"].append((i,))
    short = [i for i, p in enumerate(pairs) if dot(p, p) <= 6]
    for i, j in combinations(short, 2):
        p, q = pairs[i], pairs[j]
        a, b, c = sorted(
            [dot(p, p), dot(q, q), sum((x - y) ** 2 for x, y in zip(p, q))]
        )
        if c <= 6:
            terms[f"t{a // 2}{b // 2}{c // 2}"].append((i, j))
    if list(map(len, terms.values())) != [
        12,
        6,
        24,
        12,
        24,
        8,
        24,
        36,
        72,
        72,
        72,
        72,
        24,
    ]:
        raise ArithmeticError("incorrect coordination")
    return pairs, list(terms.values())


NEIGHBORS, TERMS = stencils()


def design(sites, basis, spins):
    a, b, c = basis
    dual = [cross(b, c), cross(c, a), cross(a, b)]
    n = len(spins)
    if abs(dot(a, dual[0])) != 2 * n:
        raise ArithmeticError("wrong period")

    def index(r):
        return tuple(dot(r, k) % (2 * n) for k in dual)

    values = {index(p): q for p, q in zip(sites, spins, strict=True)}
    if len(values) != n:
        raise ArithmeticError("duplicated site")
    shifts = list(map(index, NEIGHBORS))
    sums = [0] * len(TERMS)
    for r, s in values.items():
        ring = [values[tuple((x + y) % (2 * n) for x, y in zip(r, d))] for d in shifts]
        for j, t in enumerate(TERMS):
            if j < 6:
                sums[j] += s * sum(ring[i] for (i,) in t)
            else:
                sums[j] += s * sum(ring[i] * ring[k] for i, k in t)
    x = F(n + sum(spins), 2 * n)
    return [x**k for k in range(4)] + [F(v, n * len(t)) for v, t in zip(sums, TERMS)]


def labels():
    if sha256(BA.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("different BA10-18 archive")
    with ZipFile(BA) as archive:
        data = archive.read("ba10-18.xyz").decode().strip().split("\n\n")
    for record in data:
        rows = record.splitlines()
        name, family, _, total = rows[1].split()
        if not (name.startswith("AgCu-") and family == "fcc"):
            continue
        n = int(rows[0])
        raw = [tuple(F(x) for x in row.split()[-3:]) for row in rows[2:]]
        half = min(abs(x) for v in raw for x in v if x)
        grid = [tuple(int(x / half) for x in v) for v in raw]
        if any(x != half * k for r, g in zip(raw, grid) for x, k in zip(r, g)):
            raise ArithmeticError(name)
        spins = [{"Ag": -1, "Cu": 1}[r.split()[0]] for r in rows[2 : 2 + n]]
        yield n, design(grid[:-3], grid[-3:], spins), F(total) / n


def candidates():
    def occupancy(n, mask):
        return [2 * ((mask >> j) & 1) - 1 for j in range(n)]

    def primitive(h, mask):
        def to_cartesian(p):
            return tuple(sum(p) - x for x in p)

        sites = [to_cartesian(p) for p in product(*(range(h[j][j]) for j in range(3)))]
        return design(sites, list(map(to_cartesian, h)), occupancy(len(sites), mask))

    a = design(BOX, [(4, 0, 0), (2, 4, 0), (2, 0, 4)], occupancy(32, 331092987))
    b = design(BOX, [(4, 0, 0), (2, 4, 2), (0, 0, 4)], occupancy(32, 331092987))
    c = primitive([(1, 1, 1), (0, 4, 0), (0, 0, 4)], 42421)
    left = primitive([(1, 0, 0), (0, 1, 1), (0, 0, 2)], 1)
    right = primitive([(2, 0, 0), (0, 2, 0), (0, 0, 2)], 61)
    d = b[:4] + [(u + v) / 2 for u, v in zip(left[4:], right[4:])]
    if a != b or b[:4] != c[:4] or b[1] != F(9, 16) or left[1] + right[1] != 2 * b[1]:
        raise ArithmeticError("composition or structural identity")
    return b, c, d, left, right


def fit(train, weights, ridge):
    if sum(weights.values()) <= 0 or sum(weights[n] for n, _, _ in train) != len(train):
        raise ValueError("wrong fit weight")
    gram = [[F() for _ in range(SIZE + 1)] for _ in range(SIZE)]
    for n, row, y in train:
        scaled = [weights[n] * v for v in row]
        for i, x in enumerate(scaled):
            for j, v in enumerate(row + [y]):
                gram[i][j] += x * v
    for j in range(1, SIZE):
        gram[j][j] += ridge
    # The regularizer is strictly positive away from the intercept, which
    # has nonzero data weight. Every leading principal minor is positive.
    aug = [row.copy() for row in gram]
    for j in range(SIZE):
        pivot = aug[j][j]
        if pivot <= 0:
            raise ArithmeticError("nonpositive pivot")
        aug[j] = [x / pivot for x in aug[j]]
        for i, row in enumerate(aug):
            if i != j:
                aug[i] = [a - row[j] * b for a, b in zip(row, aug[j])]
    beta = [row[-1] for row in aug]
    if any(dot(row[:-1], beta) != row[-1] for row in gram):
        raise ArithmeticError("nonzero normal-equation residual")
    return beta


def errors(values):
    n = len(values)
    return [
        round(float(sum(abs(x) for x in values) / n), 9),
        round(sqrt(sum(x * x for x in values) / n), 9),
    ]


def check():
    data = list(labels())
    train = [v for v in data if v[0] < 8]
    test = [v for v in data if v[0] == 8]
    sizes = Counter(n for n, _, _ in train)
    if [sizes[n] for n in range(1, 8)] != [2, 2, 6, 19, 28, 80, 104] or len(
        test
    ) != 390:
        raise ArithmeticError("changed split")
    base = json.loads((HERE / "hamiltonian.json").read_text())
    frozen = base["polynomial"] + [base["couplings"][k] for k in KEYS]
    unit = {n: F(1) for n in sizes}
    balanced = {n: F(len(train), len(sizes) * k) for n, k in sizes.items()}
    b, c, d, _, _ = candidates()
    summary = {}
    for name, weights, ridge in [
        ("frozen_objective", unit, F(1, 10000)),
        ("size_balanced", balanced, F(1, 10000)),
        ("ridge_006", unit, F(6, 1000)),
    ]:
        beta = fit(train, weights, ridge)
        if name == "frozen_objective":
            discrepancy = max(abs(x - F(y)) for x, y in zip(beta, frozen, strict=True))
            if discrepancy >= F(1, 10**10):
                raise ArithmeticError("different fit")
        by_x = defaultdict(list)
        for _, row, y in test:
            by_x[row[1]].append(1000 * (dot(row, beta) - y))
        groups = list(by_x.values())
        raw = errors([x for g in groups for x in g])
        centered = errors([x - sum(g) / len(g) for g in groups for x in g])

        def diff(u):
            return round(float(1000 * (dot(u, beta) - dot(b, beta))), 9)

        summary[name] = dict(
            ridge=str(ridge),
            mae=raw[0],
            rmse=raw[1],
            centered_mae=centered[0],
            centered_rmse=centered[1],
            C16_minus_B=diff(c),
            D_minus_B=diff(d),
        )
    return dict(
        units="meV/atom",
        size_counts=[sizes[n] for n in range(1, 8)],
        max_baseline_coefficient_difference_eV=float(discrepancy),
        fits=summary,
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
