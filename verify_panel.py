"""Second check of site_panel.json. Python 3.11+, only the public BA10-18 data.

Use the dual of each input Cartesian cell instead of a primitive FCC tiling,
count all 48 orientations rather than canonical words, and eliminate feature
columns over the rationals. Use Cartesian residues mod 16 for all distances.
"""

from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, combinations_with_replacement, permutations, product
import json
from pathlib import Path
from sys import argv
from zipfile import ZipFile

SOURCE = "4a262d0f70a0397dd2cc412ca721216c4c27ce708a1d57b85927e3a869c5d828"
GROUP = list(product(permutations([0, 1, 2]), product((1, -1), repeat=3)))
SHELLS = [
    sorted(v for v in product(range(-3, 4), repeat=3) if sum(x * x for x in v) == 2 * k)
    for k in range(1, 7)
]
ZERO = (0, 0, 0)


def test(ok, what):
    if not ok:
        raise ArithmeticError(what)


def rotated(q):
    return [tuple(s * q[i] for i, s in zip(p, sign)) for p, sign in GROUP]


def cross(u, v):
    return tuple(u[j - 2] * v[j - 1] - u[j - 1] * v[j - 2] for j in range(3))


def dot(u, v):
    return sum(x * y for x, y in zip(u, v, strict=True))


class ReadCell:
    def __init__(self, rows):
        raw = [[F(x) for x in line.split()[-3:]] for line in rows[2:]]
        half = min(abs(x) for p in raw for x in p if x)
        self.a = 2 * half
        v = [tuple(int(x / half) for x in t) for t in raw]
        test(
            all(
                dot(p, p) % 2 == 0 and all(y == half * x for x, y in zip(p, t))
                for p, t in zip(v, raw)
            ),
            "metric",
        )
        self.occ = tuple(int(row.split()[0] == "Cu") for row in rows[2:10])
        a, b, c = v[8:]
        test(abs(dot(a, cross(b, c))) == 16, "volume")
        self.dual = (cross(b, c), cross(c, a), cross(a, b))
        key = [self.key(p) for p in v[:8]]
        owner = {q: i for i, q in enumerate(key)}
        self.move = {
            q: tuple(owner[tuple((x + y) % 16 for x, y in zip(q, t))] for t in key)
            for q in key
        }
        test(len(self.move) == 8, "origins")
        self.mask = {
            q: sum(self.occ[j] << i for i, j in enumerate(row))
            for q, row in self.move.items()
        }
        test(len(set(self.mask.values())) == 8, "primitive eight")

    def key(self, v):
        return tuple(dot(h, v) % 16 for h in self.dual)

    def shell_hists(self):
        words = [0] * 384
        out = {}
        count = [[t] for t in self.occ]
        # Binary words, most significant bit at the central site.
        for k, layer in enumerate([[ZERO], *SHELLS]):
            c = [0] * 8
            for v in layer:
                masks = [self.mask[self.key(t)] for t in ROTATIONS[v]]
                for j, m in enumerate(masks):
                    for i in range(8):
                        words[8 * j + i] = 2 * words[8 * j + i] + ((m >> i) & 1)
                for i in range(8):
                    c[i] += (masks[0] >> i) & 1
            if k:
                for i in range(8):
                    count[i].append(c[i])
                out["counts", k] = Counter(map(tuple, count))
                out["full", k] = Counter(words)
        return out


ROTATIONS = {p: rotated(p) for layer in [[ZERO], *SHELLS] for p in layer}


def load(path):
    test(sha256(path.read_bytes()).hexdigest() == SOURCE, "BA10-18 digest")
    with ZipFile(path) as f:
        blocks = f.read("ba10-18.xyz").decode().strip().split("\n\n")
    cells = {}
    for b in blocks:
        lines = b.splitlines()
        if (
            lines[0] == "8"
            and lines[1].startswith("AgCu-")
            and lines[1].split()[1] == "fcc"
        ):
            cells[int(lines[1].split()[0].split("-")[1])] = ReadCell(lines)
    test(len(cells) == 390, "size")
    return cells


def vector_rank(h, edges):
    """Transpose. Each feature is a sparse column on the list of gap edges."""
    graph = defaultdict(list)
    for i, (a, b) in enumerate(edges):
        graph[a].append((i, 1))
        graph[b].append((i, -1))
    columns = defaultdict(Counter)
    for n, links in graph.items():
        for word, amount in h[n].items():
            for k, sign in links:
                columns[word][k] += amount * sign
    # All rotated images of an indicator are duplicate columns.
    unique = {
        tuple(sorted((i, a) for i, a in col.items() if a)) for col in columns.values()
    }
    piv = {}
    for col in sorted(unique, key=lambda v: (len(v), v)):
        values = {j: F(x) for j, x in col}
        while values:
            i = max(values)
            a = values[i]
            if i not in piv:
                piv[i] = {j: x / a for j, x in values.items()}
                break
            for j, x in piv[i].items():
                values[j] = values.get(j, 0) - a * x
                if not values[j]:
                    del values[j]
    return len(piv)


def ties(h, comparisons):
    return [list(x) for x in comparisons if h[x[0]] == h[x[1]]]


def check_winners(h, cert, groups):
    target = {int(i): k for i, k in cert["tied_targets"].items()}
    mid = {int(i): (a, b) for i, (a, b) in cert["midpoint_targets"].items()}
    exposed = set(cert["strict_targets"])
    rewards = {int(i): int(bits, 2) for i, bits in cert["rewarded_words"].items()}
    test(len(exposed) == cert["strict_count"], "winner count")
    for g in groups:
        for i in g:
            test((i in target) + (i in mid) + (i in exposed) == 1, "classification")
            if i in target:
                test(
                    target[i] in g and i != target[i] and h[i] == h[target[i]],
                    "tie certificate",
                )
            elif i in mid:
                a, b = mid[i]
                test(
                    a in g
                    and b in g
                    and len({a, b, i}) == 3
                    and h[i] + h[i] == h[a] + h[b],
                    "midpoint certificate",
                )
            else:
                # A single oriented indicator, averaged over the group, is a
                # positive multiple of its symmetry class indicator.
                reward = rewards.get(i, -1)
                test(i not in rewards or reward in h[i], "witness word")
                for j in g:
                    if i != j:
                        test(
                            not h[j].keys() <= h[i].keys()
                            or h[i][reward] > h[j][reward],
                            "separator",
                        )


def verify_messages(cells, out, basis, panel, pairs):
    # In half-edge coordinates 2 e_i belongs to FCC, so 16 e_i is a period.
    # Retain every signed-permutation orbit modulo 16 separately. The sum of
    # the corresponding neighbor multisets refines every distance-only update.
    radial = [
        [(q) for q in set(tuple(t % 16 for t in im) for im in rotated(v))]
        for v in combinations_with_replacement(range(9), 3)
        if sum(v) % 2 == 0
    ]
    test(len({t for qs in radial for t in qs}) == 2048, "incomplete Cartesian orbits")
    for bins, name in [(SHELLS[:2], "two_shells"), (radial, "orbit_bound")]:
        colors = {n: c.occ for n, c in cells.items()}
        sets = {}
        for n, c in cells.items():
            # Store multiplicities of equal translation maps, then build a
            # histogram of neighbor classes rather than listing each edge.
            sets[n] = [
                list(Counter(c.move[c.key(v)] for v in orbit).items()) for orbit in bins
            ]
        for row in out[name]:
            before = len({t for a in colors.values() for t in a})
            vocab = {}
            fresh = {}
            for n, old in colors.items():
                code = [[(old[i],)] for i in range(8)]
                for group in sets[n]:
                    states = [{} for _ in range(8)]
                    for targets, weight in group:
                        for j, to in enumerate(targets):
                            c = old[to]
                            states[j][c] = states[j].get(c, 0) + weight
                    for j in range(8):
                        code[j].append(tuple(sorted(states[j].items())))
                fresh[n] = [vocab.setdefault(tuple(s), len(vocab)) for s in code]
            test(
                row["classes"] == len(vocab)
                and row["stable"] == (before == len(vocab)),
                "refinement",
            )
            colors = fresh
            h = {n: Counter(v) for n, v in colors.items()}
            test(ties(h, pairs) == row["tied_pairs"], "message ties")
            test(
                vector_rank(h, basis) == row["rank_all"]
                and vector_rank(h, panel) == row["rank_24"],
                "message rank",
            )
        test(out[name][-1]["stable"], "unstable")
        print(
            name,
            len(bins),
            "edge types, final ties",
            len(row["tied_pairs"]),
            "rank",
            row["rank_all"],
        )


def verify_examples(cells, pairs, panel):
    # This one six-site support already singles out all other comparisons.
    # The full maximal-support test in site_panel.py is needed for the reverse inclusion.
    probe = [ZERO, (0, 0, 2), (0, 1, 1), (1, 0, 3), (1, 1, 0), (2, 2, 2)]
    test(
        max(sum((x - y) ** 2 for x, y in zip(u, v)) for u, v in combinations(probe, 2))
        < 16,
        "probe diameter",
    )

    def law(cell, shape):
        frames = [[cell.mask[cell.key(v)] for v in rotated(q)] for q in shape]
        return Counter(
            sum(((m >> i) & 1) << j for j, m in enumerate(frame))
            for frame in zip(*frames)
            for i in range(8)
        )

    test(
        ties({n: law(c, probe) for n, c in cells.items()}, pairs) == panel,
        "six-site panel",
    )
    tetra = [ZERO, (1, 1, 0), (1, 0, 1), (0, 1, 1)]
    for n, want in [(566, [0, 192, 0, 192, 0]), (567, [48, 0, 288, 0, 48])]:
        c = cells[n]
        h = law(c, tetra)
        test(
            [sum(v for w, v in h.items() if w.bit_count() == k) for k in range(5)]
            == want,
            "tetrahedra",
        )
        test(
            c.mask[c.key((2, 0, 0))] == 255 - c.mask[c.key(ZERO)],
            "odd-product cancellation",
        )
        test(
            all(c.key(q) == (0, 0, 0) for q in [(4, 0, 0), (0, 4, 0), (0, 0, 4)]),
            "box period",
        )
        for q, v in zip(
            [(0, 0, 0), (0, 0, 2), (0, 1, 1), (0, 2, 2), (1, 1, 2), (2, 2, 2)],
            [1, F(-2, 3), 0, F(1, 3), 0, 0],
            strict=True,
        ):
            pair = law(c, [ZERO, q])
            test(1 - F(pair[1] + pair[2], 192) == v, "pair orbit")
    print("Matched the 24-pair panel and tetrahedron proof from direct quotient masks.")


def main(path):
    data = json.loads(
        Path(__file__).with_name("data").joinpath("site_panel.json").read_text()
    )
    cells = load(path)
    groups = [
        [n for n, c in sorted(cells.items()) if sum(c.occ) == k] for k in range(1, 8)
    ]
    test([len(g) for g in groups] == [20, 42, 86, 94, 86, 42, 20], "composition counts")
    for g, edge in zip(
        groups, ["3.95", "3.89", "3.84", "3.78", "3.72", "3.66", "3.60"], strict=True
    ):
        test({cells[i].a for i in g} == {F(edge)}, "metric by composition")
    basis = [(u, v) for g in groups for u, v in zip(g, g[1:])]
    pairs = sorted(p for g in groups for p in combinations(g, 2))
    panel = data["original_below_2a"]
    test(len(basis) == 383 and len(pairs) == 13783, "panel sizes")
    verify_examples(cells, pairs, panel)
    all_h = {n: c.shell_hists() for n, c in cells.items()}
    for row in data["shared_site_function"]:
        mode, k = row["inputs"], row["shells"]
        h = {n: r[mode, k] for n, r in all_h.items()}
        remains = ties(h, pairs)
        test(
            remains == row["tied_pairs"] and len(remains) == row["remaining_ties"],
            "tied pairs",
        )
        test(
            row["resolved_pairs"] == [p for p in panel if p not in remains],
            "original panel",
        )
        test(row["rank_24"] == vector_rank(h, panel), "original rank")
        test(row["rank_all"] == vector_rank(h, basis), "full rank")
        if mode == "full" and k <= 3:
            check_winners(h, data["within_composition_winners"][str(k)], groups)
        print(
            mode,
            k,
            "ties",
            len(remains),
            "ranks",
            row["rank_24"],
            row["rank_all"],
            flush=True,
        )
    verify_messages(cells, data["distance_refinement"], basis, panel, pairs)
    print(
        "All catalogue comparisons, ranks, winner certificates and refinement checks passed."
    )


if __name__ == "__main__":
    if len(argv) != 2:
        raise SystemExit("usage: python3 -I -B verify_panel.py ba10-18.zip")
    main(Path(argv[1]))
