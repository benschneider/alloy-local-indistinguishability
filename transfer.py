"""Retrospective transfer of the six fixed calibrations to the BA10-18 FCC panel."""

import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile
from survey import (
    AXES,
    BA,
    DIGEST,
    HERE,
    descriptors,
    dot,
    equivalence,
    geometry,
    motif_words,
)


def four_site_check(data, classes):
    """A post-hoc test of body order using equal-composition pairs in the archive."""
    names = [f"AgCu-{i}" for i in (439, 548, 443, 550)]
    if names[:2] not in classes or names[2:] not in classes:
        raise ArithmeticError("missing short-range equivalence")
    ends = [(0, 0, 0), (4, 0, 0)]
    # Every FCC segment of squared length 16 is equivalent to this one.
    directions = [v for v in product(range(-4, 5), repeat=3) if dot(v, v) == 16]
    if sorted(directions) != sorted(AXES):
        raise ArithmeticError("unexpected orbit")
    third = [
        v
        for v in product(range(-4, 5), repeat=3)
        if sum(v) % 2 == 0
        and all(0 < sum((a - b) ** 2 for a, b in zip(v, t)) <= 16 for t in ends)
    ]
    if len(third) != 45:
        raise ArithmeticError("third-site count")
    shapes = ends + third
    entries = {
        block.splitlines()[1].split()[0]: block
        for block in data
        if block.splitlines()[1].split()[0] in names
    }
    laws, targets = [], []
    for name in names:
        _, energy, half, _, key, spin = geometry(entries[name])
        if abs(2 * half - 3.89) > 1e-6 or sum(q > 0 for q in spin.values()) != 2:
            raise ArithmeticError("changed metric or composition")
        laws.append(motif_words(key, spin, shapes))
        targets.append(Fraction(energy) * 125)
    # Equality of the two *differences*, including the letters at both endpoints.
    for k in range(2, len(shapes)):
        mask = 3 | (1 << k)
        a, b, c, d = [Counter(w & mask for w in law) for law in laws]
        if a + d != b + c:
            raise ArithmeticError(("triangle separates", shapes[k]))

    def products(points):
        mask = sum(1 << shapes.index(v) for v in points)
        return [
            Fraction(
                sum((-1) ** (len(points) - (w & mask).bit_count()) for w in law),
                len(law),
            )
            for law in laws
        ]

    pair = products(ends)
    fourth = ends + [(1, 0, 1), (1, 0, -1)]
    values = products(fourth)
    if pair != [Fraction(2, 3), 1] * 2 or values != [
        0,
        0,
        Fraction(1, 3),
        Fraction(2, 3),
    ]:
        raise ArithmeticError("wrong moments")
    gaps = [targets[0] - targets[1], targets[2] - targets[3]]
    return dict(
        order=names,
        common_cu_fraction=0.25,
        a_ang=3.89,
        third_sites=len(third),
        paired_word_checks=8 * len(third),
        p8=list(map(str, pair)),
        four_site_motif=fourth,
        four_site_products=list(map(str, values)),
        tabulated_gaps=list(map(float, gaps)),
        minimax_common_gap_error=float(abs(gaps[0] - gaps[1]) / 2),
    )


def load(source=BA):
    from response import gaps
    from refit import KEYS, design

    model = json.loads((HERE / "hamiltonian.json").read_text())
    beta = [
        Fraction(x) for x in model["polynomial"] + [model["couplings"][k] for k in KEYS]
    ]
    if hashlib.sha256(Path(source).read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected dataset")
    with ZipFile(source) as z:
        data = z.read("ba10-18.xyz").decode().strip().split("\n\n")
    words = {}
    groups = defaultdict(list)
    for block in data:
        if not block.startswith("8\nAgCu-") or block.split()[2] != "fcc":
            continue
        name, y, h, sites, key, spin = geometry(block)
        cu = sum(v > 0 for v in spin.values())
        p, penalty = map(float, descriptors(sites, key, spin))
        y = float(y) * 1000 / 8
        words[name] = motif_words(key, spin)
        basis = [
            tuple(round(float(x) / h) for x in line.split())
            for line in block.splitlines()[10:]
        ]
        row = design([r for r, s in sites], basis, [s for r, s in sites])
        groups[cu].append((y, float(1000 * dot(row, beta)), p, penalty, h, name))
    if sum(map(len, groups.values())) != 390 or len(groups) != 7:
        raise ValueError("changed split")
    for group in groups.values():
        if max(g[4] for g in group) - min(g[4] for g in group) > 1e-5:
            raise ValueError("metric changes inside composition")
    classes = equivalence(words)
    reference = json.loads((HERE / "pairs.json").read_text())["pairs"]
    expected = sorted([[f"AgCu-{i}" for i in row["ids"]] for row in reference])
    if classes != expected:
        raise ValueError(
            "archive and lattice catalog have different equivalence classes"
        )
    invariants = {
        name: (p8, ell) for group in groups.values() for _, _, p8, ell, _, name in group
    }
    for row in reference:
        a, b = [invariants[f"AgCu-{i}"] for i in row["ids"]]
        for x, y, k in zip(a, b, ["delta_p8", "delta_L"]):
            if abs(x - y - float(Fraction(row[k]))) > 1e-12:
                raise ArithmeticError("archive and catalog give different witnesses")
    return (
        groups,
        classes,
        four_site_check(data, classes),
        {k: v["gap_meV"] for k, v in gaps().items()},
    )


def score(groups, delta):
    stats = {}
    pairs = 0
    total = [0.0, 0.0, 0.0]
    correct = [0, 0, 0]
    predicted_ties = [0, 0, 0]
    observed_ties = 0
    for cu, rows in sorted(groups.items()):
        observed = [v[0] for v in rows]
        predictions = [
            (base, base + 12 * delta * (p - 0.75), base - delta * penalty)
            for _, base, p, penalty, _, _ in rows
        ]
        by_model = list(zip(*predictions))
        errors = []
        for a, b in combinations(range(len(rows)), 2):
            gap = observed[a] - observed[b]
            predicted = [pred[a] - pred[b] for pred in by_model]
            errors.append([abs(value - gap) for value in predicted])
            # Use 1e-9 meV/atom for roundoff only. Report predicted ties
            # separately among the pairs with a nonzero tabulated gap.
            if abs(gap) < 1e-9:
                observed_ties += 1
                continue
            for i, value in enumerate(predicted):
                if abs(value) < 1e-9:
                    predicted_ties[i] += 1
                elif value * gap > 0:
                    correct[i] += 1
        group_mae = [fmean(v) for v in zip(*errors)]
        pairs += len(errors)
        for i, m in enumerate(group_mae):
            total[i] += len(errors) * m
        # Avoid an arbitrary tie break. Regret spans all tied predictions.
        regret = []
        for pred in by_model:
            picked = [
                y - min(observed)
                for y, p in zip(observed, pred)
                if p <= min(pred) + 1e-9
            ]
            regret.append([min(picked), max(picked)])
        stats[cu] = dict(
            cells=len(rows),
            a_ang=2 * rows[0][4],
            pairs=len(errors),
            mae=group_mae,
            regret=regret,
        )
    return dict(
        pairs=pairs,
        observed_ties=observed_ties,
        correct=correct,
        predicted_ties=predicted_ties,
        pooled_mae=[x / pairs for x in total],
        equal_composition_mae=[
            fmean(s["mae"][i] for s in stats.values()) for i in range(3)
        ],
        by_cu=stats,
    )


def tied_pairs(groups, classes, delta):
    """Keep all tied groups. Set no threshold based on the observed energies."""
    indist = {frozenset(p) for g in classes for p in combinations(g, 2)}
    records = []
    for cu, rows in sorted(groups.items()):
        for a, b in combinations(rows, 2):
            if abs(a[1] - b[1]) >= 1e-9:
                continue
            geom = frozenset([a[5], b[5]]) in indist
            if geom and a[2:4] == b[2:4]:
                raise ArithmeticError("no longer-range witness to distinct structures")
            records.append(
                dict(
                    names=[a[5], b[5]],
                    cu=cu,
                    short_words_agree=geom,
                    observed=a[0] - b[0],
                    shell8=12 * delta * (a[2] - b[2]),
                    perpendicular=-delta * (a[3] - b[3]),
                )
            )
    if {frozenset(x["names"]) for x in records if x["short_words_agree"]} != indist:
        raise ArithmeticError("geometrical tie with distinct fitted energies")

    def counts(selected):
        result = {}
        for which in ("shell8", "perpendicular"):
            scores = [x["observed"] * x[which] for x in selected]
            result[which] = dict(
                correct=sum(q > 0 for q in scores),
                wrong=sum(q < 0 for q in scores),
                tied=sum(q == 0 for q in scores),
            )
        return result

    return dict(
        all_model_ties=counts(records),
        short_word_ties=counts([r for r in records if r["short_words_agree"]]),
        details=records,
    )


if __name__ == "__main__":
    groups, classes, quartet, deltas = load()
    results = {key: score(groups, delta) for key, delta in deltas.items()}
    print(
        json.dumps(
            dict(
                model_order=["base", "shell8", "perpendicular"],
                units="meV/atom except counts and lattice parameter in angstrom",
                primary=results["h12"],
                four_site_check=quartet,
                ties=tied_pairs(groups, classes, deltas["h12"]),
                sensitivity={
                    k: {x: v[x] for x in ("pooled_mae", "correct", "predicted_ties")}
                    for k, v in results.items()
                },
            ),
            indent=2,
        )
    )
