"""Independent gap-rank check from the BA10-18 ZIP, without a feature library.

Tile a primitive 8 x 8 x 8 torus directly from the input cells. Test products of
Cu indicators by set intersection instead of spin parity. All lower subsets are
included, so the two product bases have the same span. All six-site witnesses
are reevaluated, and independent counts of whole words bound the full image.
"""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from zipfile import ZipFile

from cutoffs import independent_sets
from survey import BA, DIGEST, HERE


def plus(p, q):
    return tuple((a + b) % 8 for a, b in zip(p, q, strict=True))


def primitive(r):
    if sum(r) % 2:
        raise ArithmeticError("not FCC")
    return tuple((sum(r) // 2 - x) % 8 for x in r)


def tile(block):
    lines = block.splitlines()
    raw = [[Fraction(x) for x in line.split()[-3:]] for line in lines[2:]]
    half = min(abs(x) for v in raw for x in v if x)
    if any(x % half for v in raw for x in v):
        raise ArithmeticError("nonintegral coordinate")
    points = [primitive([int(x / half) for x in p]) for p in raw]
    # The index is eight, so 8 times any primitive translation is a period.
    periods = {(0, 0, 0)}
    for p in points[8:]:
        periods = {plus(t, tuple(k * x for x in p)) for t in periods for k in range(8)}
    origins = points[:8]
    spins = {
        plus(t, r): int(line.split()[0] == "Cu")
        for t in periods
        for line, r in zip(lines[2:10], origins, strict=True)
    }
    if len(periods) != 64 or len(spins) != 512:
        raise ArithmeticError("bad primitive tiling")
    return {
        r: sum(spins[plus(r, t)] << k for k, t in enumerate(origins)) for r in spins
    }


def columns(order, ids):
    if sha256(BA.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("different archive")
    with ZipFile(BA) as f:
        data = f.read("ba10-18.xyz").decode().strip().split("\n\n")
    blocks = {x.splitlines()[1].split()[0]: x for x in data}
    cells = [tile(blocks[f"AgCu-{i}"]) for i in ids]
    result = {}
    for p in order:
        images = [
            primitive([a * b for a, b in zip(v, signs, strict=True)])
            for v in permutations(p)
            for signs in product([-1, 1], repeat=3)
        ]
        result[p] = tuple(
            int.from_bytes(bytes(c[v] for v in images), "little") for c in cells
        )
    return result


def rank(rows):
    """Exact rational column reduction, with no tolerance or matrix library."""
    matrix = [list(map(Fraction, row)) for row in set(rows) if any(row)]
    count = 0
    while matrix:
        r = matrix.pop()
        j = next(j for j, x in enumerate(r) if x)
        count += 1
        new = []
        for s in matrix:
            if s[j]:
                factor = s[j] / r[j]
                s = [x - factor * y for x, y in zip(s, r, strict=True)]
            if any(s):
                new.append(s)
        matrix = new
    return count


def lenses():
    zero = (0, 0, 0)
    points = [p for p in product(range(-4, 5), repeat=3) if sum(p) % 2 == 0]
    for d in ((4, 0, 0), (3, 3, 0), (4, 1, 1), (4, 2, 0), (3, 3, 2)):
        t = sum(x * x for x in d)
        rest = [
            p
            for p in points
            if p not in (zero, d)
            and sum(x * x for x in p) <= t
            and sum((x - y) ** 2 for x, y in zip(p, d)) <= t
        ]
        yield t // 2, (zero, d), rest


def all_order_bound(lens, col, pairs, linked):
    """Check each forced equality of differences directly with word multisets."""
    _, ends, rest = lens
    indexes = [row["ids"] for row in pairs]
    relations = [(indexes.index(i), indexes.index(j)) for i, j in linked]
    zero = [i for i, row in enumerate(pairs) if row["delta_p8"] == "0"]
    # Transpose 384-bit columns into one occupation word per cubic frame.
    words = []
    for k in range(48):
        values = [col[p][k] for p in [*ends, *rest]]
        words.append(
            [sum(((v >> j) & 1) << i for i, v in enumerate(values)) for j in range(384)]
        )
    count = 0
    for keep in independent_sets(rest, 16):
        mask = 3 | (keep << 2)
        hist = [Counter(w & mask for w in row) for row in words]
        for i, j in relations:
            if hist[2 * i] + hist[2 * j + 1] != hist[2 * j] + hist[2 * i + 1]:
                raise ArithmeticError("word differences disagree")
        if any(hist[2 * i] != hist[2 * i + 1] for i in zero):
            raise ArithmeticError("lost a zero")
        count += 1
    if count != 97 or len({i for ij in relations for i in ij} | set(zero)) != 18:
        raise ArithmeticError("incomplete set of constraints")
    return count


def contrast(indicators):
    counts = [r.bit_count() for r in indicators]
    return tuple(a - b for a, b in zip(counts[::2], counts[1::2], strict=True))


def intersect(left, right):
    return tuple(a & b for a, b in zip(left, right, strict=True))


def projected_ranks(rows, pairs):
    return [
        rank(
            [
                tuple(x for x, p in zip(v, pairs, strict=True) if p["cu"] == n)
                for v in rows
            ]
        )
        for n in range(1, 8)
    ]


def check():
    data = json.loads((HERE / "ranks.json").read_bytes())
    pairs = json.loads((HERE / "pairs.json").read_bytes())["pairs"]
    ids = [i for p in pairs for i in p["ids"]]
    shapes = list(lenses())
    col = columns({p for _, ends, rest in shapes for p in [*ends, *rest]}, ids)
    checked = all_order_bound(shapes[0], col, pairs, data["equal_gaps_at_shell8"])
    by_order = {m: set() for m in (2, 3, 4, 5)}
    result = []
    for item in data["records"]:
        shell = item["shell"]
        for s, (u, v), rest in shapes:
            if s != shell:
                continue
            allowed = {
                (p, q)
                for p, q in combinations(rest, 2)
                if sum((x - y) ** 2 for x, y in zip(p, q)) <= 2 * s
            }
            base = intersect(col[u], col[v])
            for m in by_order:
                for sub in combinations(rest, m - 2):
                    if any(edge not in allowed for edge in combinations(sub, 2)):
                        continue
                    term = base
                    for p in sub:
                        term = intersect(term, col[p])
                    by_order[m].add(contrast(term))
        rows = set()
        ranks = []
        for m, table in by_order.items():
            rows.update(table)
            ranks.append(rank(rows))
            projection = projected_ranks(rows, pairs)
            if projection != item["ranks_by_cu_count"][m - 2]:
                raise ArithmeticError((shell, m, projection))
        witnesses = []
        for shape in item["witnesses"]:
            if (
                len(shape) > 6
                or len(set(map(tuple, shape))) != len(shape)
                or any(
                    sum((a - b) ** 2 for a, b in zip(p, q)) > 2 * shell
                    for p, q in combinations(shape, 2)
                )
            ):
                raise ArithmeticError("invalid support")
            term = col[tuple(shape[0])]
            for p in shape[1:]:
                term = intersect(term, col[tuple(p)])
            witnesses.append(contrast(term))
        ranks.append(rank(witnesses))
        if projected_ranks(witnesses, pairs) != item["ranks_by_cu_count"][-1]:
            raise ArithmeticError((shell, "six-site projected ranks"))
        if ranks != item["ranks"] or ranks[-1] != {8: 12, 9: 18, 10: 18, 11: 24}[shell]:
            raise ArithmeticError((shell, ranks))
        result.append((shell, ranks))
    return dict(maximal_words_at_2a=checked, indicator_ranks=result)


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
