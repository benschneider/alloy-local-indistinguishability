"""Appendix B. Check supporting lines, local constraints and unique continuation."""

from fractions import Fraction as F
from itertools import product
import json
import regions as r
from response import require, load
from certificates import slacks, packet

PATCHES = (4, 5)
ZERO = (0, 0, 0)


def combined():
    first, left = slacks("left")
    second, right = slacks("between")
    require(first == second, "support not incident at 9/16")
    return {
        j: [(a + b) / 2 for a, b in zip(left[j], right[j], strict=True)]
        for j in PATCHES
    }


def prune(words):
    """One simultaneous round of nearest overlap consistency."""
    kept = words.copy()
    for d in r.SHIFTS:
        flags = [
            1 << r.INDEX[r.add(p, d)] if r.add(p, d) in r.INDEX else 0 for p in r.STAR
        ]
        keep_mask = sum(flags)
        opposite = r.remap(words, flags)
        kept = {w for w in kept if w & keep_mask in opposite}
    return kept


def groups():
    cells = load("orders.json")
    return r.rotations(r.translations(cells["record"])) | r.rotations(
        r.translations(cells["alternate"])
    )


def candidates(margins, cuts):
    law = {j: {w for w, v in enumerate(margins[j]) if v < cuts[j]} for j in PATCHES}
    nc, words = r.stars(law)
    counts = [len(law[4]), len(law[5]), nc, len(words)]
    while True:
        pruned = prune(words)
        if len(pruned) == len(words):
            return counts, words
        counts.append(len(pruned))
        words = pruned


def placements(j, radius):
    """Count each translated, rotated support once. Verify all orderings induce the same price."""
    data = packet("fcc")
    stabilizer = {tuple(q) for q in data["groups"][j]}
    points = [(b + c, a + c, a + b) for a, b, c, _ in data["sites"][j]]
    # Translationally equivalent orderings of the same support must agree.
    canonical = {}
    supports = set()
    for motion in r.RIGID:
        image = [r.turn(p, motion) for p in points]
        lo = tuple(map(min, zip(*image)))
        local = tuple(tuple(x - y for x, y in zip(p, lo)) for p in image)
        mapping = canonical.setdefault(
            frozenset(local), {p: i for i, p in enumerate(local)}
        )
        require(
            tuple(mapping[p] for p in local) in stabilizer, "inconsistent support price"
        )
        offsets = [range(-2 - min(x), 3 - max(x)) for x in zip(*image)]
        for t in product(*offsets):
            if sum(t) % 2:
                supports.add(frozenset(r.add(p, t) for p in image))
    sizes = [len(supports)]
    for _ in range(radius):
        supports = {
            frozenset(r.add(p, t) for p in support)
            for t in (ZERO, *r.SHIFTS)
            for support in supports
        }
        sizes.append(len(supports))
    return sizes


def verify():
    # The two cutoffs have the same ratio as the two placement counts.
    costs = combined()
    cuts = {4: F(1, 10000), 5: F(1, 40000)}
    counts, words = candidates(costs, cuts)
    allowed = groups()
    require(len(allowed) == 6 and all(len(g) == 32 for g in allowed), "wrong orbits")
    require(words == set().union(*allowed) and len(words) == 192, "extra stars")
    # Each exact projection fixes every neighbor. These unique matches
    # extend to the known infinite crystal, including all overlaps.
    for d in r.SHIFTS:
        indices = [
            (i, r.INDEX[r.add(p, d)])
            for i, p in enumerate(r.STAR)
            if r.add(p, d) in r.INDEX
        ]
        mask = sum(1 << i for i, _ in indices)
        require(len({w & mask for w in words}) == len(words), "ambiguous neighbor")
    need = {p for p in product(range(-3, 4), repeat=3) if sum(p) % 2}
    extended = {r.add(t, p) for t in (ZERO, *r.SHIFTS) for p in r.STAR}
    require(need <= extended, "incomplete sampling region")
    # One step to form stars, one per synchronous pruning round and
    # one to know all neighboring stars. Counts start with two word
    # lists, cube count and initial star count.
    steps = len(counts) - 4 + 2
    tests = {j: placements(j, steps) for j in PATCHES}
    lower = min(cuts[j] / tests[j][-1] for j in PATCHES)
    require(lower == F(1, 33600000), "bad penalty scale")
    return {
        "cutoffs_eV": {j: str(t) for j, t in cuts.items()},
        "retained_words": counts[:2],
        "cube": counts[2],
        "stars": counts[3:],
        "placements_by_radius": tests,
        "guaranteed_oscillation_meV_strictly_below": str(1000 * lower),
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
