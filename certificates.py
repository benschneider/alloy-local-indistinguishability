"""Exact checks for Appendices B and C. All energies here are in eV/atom."""

from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import combinations
from math import lcm
import json
import lzma

from response import GROUP, load, require, transform
from refit import candidates, KEYS, NEIGHBORS, TERMS, dot
from survey import HERE

ORIGIN = (0, 0, 0)
model = load("hamiltonian.json")
weights = {k: F(v) for k, v in model["couplings"].items()}
require(set(weights) == set(KEYS), "unexpected model")
B, C, D, L, R = candidates()


def energy(row):
    return dot(row[4:], [weights[k] for k in KEYS])


def points(raw):
    result = [(b + c, a + c, a + b) for a, b, c, t in raw if t == 0]
    require(len(set(result)) == len(raw), "invalid support")
    return result


def normalize(shape):
    if not shape:
        return ()
    return tuple(tuple(x - y for x, y in zip(p, shape[0])) for p in shape)


def images(shape):
    for g in GROUP:
        yield [transform(g, p) for p in shape]


@cache
def orbit(shape):
    """Translation and cubic class of an unordered cluster."""
    return min(normalize(sorted(image)) for image in images(shape))


@cache
def packet(family):
    require(family == "fcc", "only FCC")
    d = load("supports.json")
    sites = list(map(points, d["sites"]))
    require(list(map(len, sites)) == [14, 14, 14, 15, 16, 16], "patch sizes")
    groups = []
    for shape in sites:
        shift = min(shape)
        lookup = {
            tuple(x - y for x, y in zip(p, shift)): i for i, p in enumerate(shape)
        }
        group = set()
        for image in images(shape):
            shift = min(image)
            reduced = [tuple(x - y for x, y in zip(p, shift)) for p in image]
            if set(reduced) == lookup.keys():
                group.add(tuple(lookup[p] for p in reduced))
        groups.append(sorted(group))
    d["groups"] = groups
    # Each prescribed transfer cancels in the crystal average only if the
    # ordered overlaps are congruent under a single rotation and translation.
    for j, k, pairs in d["links"]:
        a = [sites[j][i] for i, _ in pairs]
        b = [sites[k][i] for _, i in pairs]
        require(
            len(set(a)) == len(a)
            and any(normalize(v) == normalize(b) for v in images(a)),
            "invalid overlap",
        )
    require(len(d["terms"]) == len(KEYS), "missing term")
    for (j, idx), stencil in zip(d["terms"], TERMS, strict=True):
        key = orbit(tuple(sites[j][i] for i in idx))
        require(
            all(
                orbit((ORIGIN, *(NEIGHBORS[i] for i in term))) == key
                for term in stencil
            ),
            "wrong cluster",
        )
    return d


def masks(indices):
    out = [0]
    for i in indices:
        out.extend([x | (1 << i) for x in out])
    return out


def classes(n, group):
    """Label the words of a support by the least bit mask in each orbit."""
    least = list(range(1 << n))
    for g in group:
        for w, v in enumerate(masks(g)):
            if v < least[w]:
                least[w] = v
    return least


@cache
def partitions():
    d = packet("fcc")
    return [classes(len(ps), g) for ps, g in zip(d["sites"], d["groups"], strict=True)]


def slacks(which):
    d = packet("fcc")
    with lzma.open(HERE / (which + ".json.xz"), "rt") as f:
        cert = json.load(f)
    slope, intercept = map(F, (cert["slope"], cert["intercept"]))
    den = cert["denominator"]
    require(type(den) is int and den > 0, "transfer denominator")
    scale = lcm(den, slope.denominator, *(v.denominator for v in weights.values()))
    costs = [[0] * (1 << len(p)) for p in d["sites"]]
    for (j, idx), key in zip(d["terms"], KEYS, strict=True):
        mask = sum(1 << i for i in idx)
        v = int(scale * weights[key])
        for w in range(len(costs[j])):
            costs[j][w] += -v if (mask & ~w).bit_count() % 2 else v
    j, i = d["anchor"]
    for w in range(len(costs[j])):
        if w >> i & 1:
            costs[j][w] -= int(scale * slope)
    for (a, b, links), entries in zip(d["links"], cert["transfer"], strict=True):
        for j, slots, sign in (
            (a, [left for left, _ in links], -1),
            (b, [r for _, r in links], 1),
        ):
            fixed = masks(slots)
            free = masks(i for i in range(len(d["sites"][j])) if i not in slots)
            for word, value in entries:
                require(
                    type(value) is int and 0 <= word < len(fixed), "invalid transfer"
                )
                amount = sign * value * (scale // den)
                for u in free:
                    costs[j][fixed[word] | u] += amount
    lower = F()
    out = {}
    for j, (cost, classes_) in enumerate(zip(costs, partitions(), strict=True)):
        sums = defaultdict(int)
        sizes = defaultdict(int)
        for k, v in zip(classes_, cost, strict=True):
            sums[k] += v
            sizes[k] += 1
        means = {k: F(v, scale * sizes[k]) for k, v in sums.items()}
        minimum = min(means.values())
        lower += minimum
        if j in (4, 5):
            out[j] = [means[k] - minimum for k in classes_]
    require(
        lower == intercept and lower + slope * B[1] == energy(B),
        "support does not certify Eq. (9)",
    )
    return energy(B), out


def domain():
    """Expand Eq. (C1) independently in Ag indicators, spin = 1 - 2 Ag."""
    slope = (energy(R) - energy(L)) / (R[1] - L[1])
    intercept = energy(L) - slope * L[1]
    require(intercept + slope * B[1] == energy(D), "chord")
    target = defaultdict(F)
    target[()] = -intercept - slope
    target[(ORIGIN,)] = slope
    k = F(3, 1000)
    target[()] += k
    for label, stencil in zip((*KEYS, "p8"), (*TERMS, None), strict=True):
        if stencil is None:
            vertices = [(ORIGIN, (4, 0, 0))]
            v = -k
        else:
            vertices = [(ORIGIN, *(NEIGHBORS[i] for i in term)) for term in stencil]
            v = weights[label] / len(vertices)
        for shape in vertices:
            for n in range(len(shape) + 1):
                for sub in combinations(shape, n):
                    target[orbit(sub)] += v * (-2) ** n
    cert = load("domain.json")
    scale = cert["scale"]
    require(type(scale) is int and scale > 0, "polynomial scale")
    actual = defaultdict(int)
    for part, (n, count) in zip(cert["parts"], [(19, 1783), (14, 257)], strict=True):
        ps = points(part["sites"])
        require(len(ps) == n, "patch size")
        z = [0] * (1 << n)
        for indices, coeff in part["terms"]:
            require(type(coeff) is int and coeff, "invalid coefficient")
            for mask in indices:
                require(
                    0 <= mask < len(z) and mask.bit_count() <= 4 and z[mask] == 0,
                    "invalid monomial",
                )
                z[mask] = coeff
                actual[orbit(tuple(p for i, p in enumerate(ps) if mask >> i & 1))] += (
                    coeff
                )
        for i in range(n):
            half = 1 << i
            for start in range(half, len(z), 2 * half):
                for w in range(start, start + half):
                    z[w] += z[w - half]
        require(
            min(z) == 0 and z.count(0) == count, "negative cost or wrong zero count"
        )
        print(n, "sites,", len(z), "assignments,", count, "zeros")
    require(
        all(actual[q] == scale * target[q] for q in actual.keys() | target.keys()),
        "Eq. (C1) coefficient mismatch",
    )
    print(
        "C16 and D relative to B (meV/atom):",
        *[float(1000 * (energy(u) - energy(B))) for u in (C, D)],
    )
    print(
        "Global minus separate P (meV/atom):",
        float(
            1000
            * dot(
                [x - (left + r) / 2 for x, left, r in zip(B[:4], L[:4], R[:4])],
                list(map(F, model["polynomial"])),
            )
        ),
    )


if __name__ == "__main__":
    domain()
