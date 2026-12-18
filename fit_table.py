"""Reproduce the two-gap site-model test in the paper from BA10-18 alone. Python 3.11+.
All arithmetic through training, the two output weights and evaluation is rational.
Print binary64 approximations only at the end. No electronic-structure code.
"""

from collections import Counter, defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path
from sys import argv
from zipfile import ZipFile

DIGEST = "4a262d0f70a0397dd2cc412ca721216c4c27ce708a1d57b85927e3a869c5d828"
PANEL = (439, 548, 443, 550)
ORIGIN = (0, 0, 0)
QUAD = ((-2, 0, 0), (2, 0, 0), (-1, 0, 1), (-1, 0, -1))


def require(ok, reason):
    if not ok:
        raise ArithmeticError(reason)


def dot(x, y):
    return sum(i * j for i, j in zip(x, y, strict=True))


def det(a, b, c):
    return sum(a[i] * (b[i - 2] * c[i - 1] - b[i - 1] * c[i - 2]) for i in range(3))


def catalog(path):
    require(sha256(path.read_bytes()).hexdigest() == DIGEST, "wrong archive")
    with ZipFile(path) as f:
        blocks = f.read("ba10-18.xyz").decode().strip().split("\n\n")
    for data in blocks:
        rows = data.splitlines()
        key, kind, _, total = rows[1].split()
        if kind != "fcc" or not key.startswith("AgCu-"):
            continue
        n = int(rows[0])
        num = int(key.split("-")[1])
        bits = [int(s.split()[0] == "Cu") for s in rows[2 : 2 + n]]
        if n == 8 and sum(bits) != 2:
            continue
        raw = [[Q(v) for v in s.split()[-3:]] for s in rows[2:]]
        h = min(abs(x) for p in raw for x in p if x)
        grid = [tuple(int(x / h) for x in p) for p in raw]
        require(
            all(
                sum(t) % 2 == 0 and all(x == h * i for x, i in zip(p, t))
                for p, t in zip(raw, grid)
            ),
            "metric",
        )
        a, b, c = grid[n:]
        require(abs(det(a, b, c)) == 2 * n, "index")

        def coset(p):
            return (
                det(p, b, c) % (2 * n),
                det(a, p, c) % (2 * n),
                det(a, b, p) % (2 * n),
            )

        sites = [coset(p) for p in grid[:n]]
        index = {q: j for j, q in enumerate(sites)}
        require(len(index) == n, "origins")

        def at(p):
            d = coset(p)
            return sum(
                bits[index[tuple((x + y) % (2 * n) for x, y in zip(t, d))]] << j
                for j, t in enumerate(sites)
            )

        table = {q: at(q) for q in [ORIGIN, *ALL]}
        yield n, num, Q(total) / n, table


ALL = [
    q
    for q in product(range(-3, 4), repeat=3)
    if 0 < dot(q, q) <= 12 and sum(q) % 2 == 0
]
SHELLS = [[q for q in ALL if dot(q, q) == 2 * j] for j in range(1, 7)]
TRI = defaultdict(list)
for i, j in combinations(sum(SHELLS[:3], []), 2):
    k = sum((a - b) ** 2 for a, b in zip(i, j))
    if k <= 6:
        TRI[tuple(sorted((dot(i, i), dot(j, j), k)))].append((i, j))
CUBIC = {
    tuple(sorted(tuple(s * v[j] for j, s in zip(p, sign)) for v in QUAD))
    for p in permutations(range(3))
    for sign in product([-1, 1], repeat=3)
}
require(len(TRI) == 7 and len(CUBIC) == 12, "stencil")


def design(n, masks):
    # Minus one for Ag, plus one for Cu. Odd Cu parity gives a positive
    # three-spin product and a negative two-spin product.
    at = masks[ORIGIN]
    x = Q(at.bit_count(), n)
    pair = [
        1 - Q(2 * sum((at ^ masks[p]).bit_count() for p in shell), n * len(shell))
        for shell in SHELLS
    ]
    tri = [
        Q(
            2 * sum((at ^ masks[p] ^ masks[q]).bit_count() for p, q in stencil),
            n * len(stencil),
        )
        - 1
        for _, stencil in sorted(TRI.items())
    ]
    return [x**j for j in range(4)] + pair + tri


def fit(rows):
    # Normal equations for unscaled eV/atom. Intercept is unpenalized.
    size = len(rows[0][0])
    cols = list(zip(*(x + [y] for x, y in rows), strict=True))
    a = [[dot(c, d) for d in cols] for c in cols[:-1]]
    for j in range(1, size):
        a[j][j] += Q(1, 10000)
    for j in range(size):
        v = a[j][j]
        require(v > 0, "nonpositive pivot")
        a[j] = [x / v for x in a[j]]
        for i in range(j + 1, size):
            a[i] = [x - a[i][j] * y for x, y in zip(a[i], a[j])]
    w = [Q(0)] * size
    for j in reversed(range(size)):
        w[j] = a[j][-1] - dot(a[j][:-1], w)
    return w


def inputs(m):
    hist = Counter()
    for i in range(8):
        n1, n2, n3 = [sum((m[p] >> i) & 1 for p in layer) for layer in SHELLS[:3]]
        hist[(m[ORIGIN] >> i) & 1, n1, n2, n3] += 1
    r = Q(sum(k * max(z[2] - 1, 0) for z, k in hist.items()), 8)
    q = Q(
        sum((m[a] & m[b] & m[c] & m[d]).bit_count() for a, b, c, d in CUBIC),
        8 * len(CUBIC),
    )
    t = Q(sum(k * max(z[3] - 8, 0) for z, k in hist.items()), 8)
    counts = Counter()
    for v, k in hist.items():
        counts[v[:3]] += k
    return [r, q, t], counts


def main(path):
    train = []
    hold = {}
    observations = {}
    neurons = {}
    hist = {}
    for n, num, y, m in catalog(path):
        row = design(n, m)
        if n < 8:
            train.append((row, y))
        else:
            hold[num] = row
            observations[num] = 1000 * y
            neurons[num], hist[num] = inputs(m)
    require(len(train) == 241 and len(hold) == 42, "split")
    beta = fit(train)
    base = {num: 1000 * dot(x, beta) for num, x in hold.items()}
    a, b, c, d = PANEL
    for i, j in [(a, b), (c, d)]:
        diff = hist[i].copy()
        diff.subtract(hist[j])
        require(
            {key: v for key, v in diff.items() if v}
            == {(0, 2, 0): -2, (0, 2, 1): 4, (0, 2, 2): -2},
            "signed histogram",
        )

    def gaps(t):
        return (t[a] - t[b], t[c] - t[d])

    require(gaps(base) == (0, 0), "base")
    g, h = gaps(observations)
    require((g, h) == (Q("0.7595"), Q("-1.271875")), "labels")
    responses = [gaps({i: r[j] for i, r in neurons.items()}) for j in range(3)]
    require(
        responses == [(Q(-1, 4), Q(-1, 4)), (0, Q(-1, 48)), (0, -1)], "filter responses"
    )
    models = {
        "frozen_baseline": (0, 0, 0),
        "counts": (-2 * (g + h), 0, 0),
        "counts_and_four_sites": (-4 * g, 48 * (g - h), 0),
        "counts_and_third_shell": (-4 * g, 0, g - h),
    }
    summary = {}
    for k, w in models.items():
        pred = {i: base[i] + dot(w, neurons[i]) for i in hold}
        e = {i: pred[i] - observations[i] for i in hold}
        v = sorted(e[i] for i in e if i not in PANEL)
        # Sum of all absolute pair differences by rank in the sorted residuals.
        mae = sum((2 * j + 1 - len(v)) * x for j, x in enumerate(v)) / 703
        require(len(v) == 38, "test size")
        summary[k] = dict(
            weights=list(map(float, w)),
            gaps=list(map(float, gaps(pred))),
            max_fit_error=float(max(map(abs, gaps(e)))),
            other_pairs_mae=float(mae),
        )
    print(
        json.dumps(
            dict(source_sha256=DIGEST, units="meV/atom", models=summary), indent=2
        )
    )


if __name__ == "__main__":
    if len(argv) != 2:
        raise SystemExit("usage: python3 -I -B fit_table.py ba10-18.zip")
    main(Path(argv[1]))
