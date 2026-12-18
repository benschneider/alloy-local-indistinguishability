"""Reconstruct Tables I and II from archived records, optionally checking BA10-18.

The loss calculation is conditional on the archived ranks and equality groups.
Run verify.py --dataset PATH to recompute those constraints and site certificates.
"""

import argparse
import csv
import hashlib
import json
import zipfile
from collections import defaultdict
from fractions import Fraction
from math import sqrt
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("table", type=Path, nargs="?", default=DATA / "gaps.csv")
parser.add_argument("dataset", type=Path, nargs="?")
args = parser.parse_args()
if not __debug__:
    parser.error("Run without -O")
with args.table.open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 24
targets = [Fraction(x["archive_meV_per_atom"]) for x in rows]
if args.dataset:
    data = args.dataset
    assert (
        hashlib.sha256(data.read_bytes()).hexdigest()
        == "4a262d0f70a0397dd2cc412ca721216c4c27ce708a1d57b85927e3a869c5d828"
    )
    with zipfile.ZipFile(data) as z:
        cells = z.read("ba10-18.xyz").decode().strip().split("\n\n")
    energies = {}
    for block in cells:
        lines = block.splitlines()
        if not lines or not lines[0].strip():
            continue
        name, lattice, total, formation = lines[1].split()
        if lattice == "fcc" and name.startswith("AgCu-") and int(lines[0]) == 8:
            energies[name] = Fraction(formation) * 125
    assert len(energies) == 390
    for x, gap in zip(rows, targets, strict=True):
        assert energies[x["left"]] - energies[x["right"]] == gap
    print("All 24 signed comparisons agree with the eight-site formation energies.")

ranks = json.loads((DATA / "ranks.json").read_text())
links = defaultdict(list)
for row in rows:
    if code := row["equal_gap_group_through_shell_8"]:
        links[code].append([int(row[key].removeprefix("AgCu-")) for key in ("left", "right")])
assert [sorted(links[c]) for c in "abcdef"] == ranks["equal_gaps_at_shell8"]
assert sorted(links["a"]) == [[434, 545], [438, 547]]

print("Table I. Minimum errors on the 24 selected gaps in meV/atom")
losses = {}
for shell, rank in [(7, 0)] + [(r["shell"], r["ranks"][-1]) for r in ranks["records"]]:
    # The zero and equality constraints span a space of precisely the reported
    # dimension. Hence each remaining group can be assigned a separate energy gap.
    groups = defaultdict(list)
    for i, x in enumerate(rows):
        if int(x["first_separating_shell"]) > shell:
            continue
        code = x["equal_gap_group_through_shell_8"] if shell == 8 else ""
        groups[code or str(i)].append(i)
    assert len(groups) == rank and all(len(v) in (1, 2) for v in groups.values())
    # For one or two observations the mean minimizes all three losses jointly.
    errors = targets.copy()
    for members in groups.values():
        pred = sum(targets[i] for i in members) / len(members)
        for i in members:
            errors[i] -= pred
    absolute = list(map(abs, errors))
    losses[shell] = absolute
    worst = rows[absolute.index(max(absolute))]
    print(
        f"Shell {shell:2d}  rank {rank:2d}  MAE {float(sum(absolute) / 24):.8f}  "
        f"RMSE {sqrt(sum(e * e for e in errors) / 24):.8f}  max {float(max(absolute)):.8f}",
        (worst["left"] + " minus " + worst["right"]) if any(errors) else "all zero",
    )

# Removing group a removes a whole independent block, so the other optima persist.
remaining = [i for i, row in enumerate(rows) if row["equal_gap_group_through_shell_8"] != "a"]
assert len(remaining) == 22
before, after = (sum(losses[k]) for k in (8, 9))
other = [sum(losses[k][i] for i in remaining) for k in (8, 9)]
drop = before - after
group_a = drop - (other[0] - other[1])
assert drop == Fraction("4.342250") and group_a == Fraction("2.612125")
for k, mae, rmse in [(8, "0.320", "0.539"), (9, "0.139", "0.354")]:
    assert round(sum(losses[k]) / 24, 3) == Fraction(mae)
    assert f"{sqrt(sum(e * e for e in losses[k]) / 24):.3f}" == rmse
assert max(losses[8]) == max(losses[9]) == Fraction("1.380125")
assert [round(v / 22, 3) for v in other] == [Fraction("0.230"), Fraction("0.151")]
assert round(100 * drop / before, 1) == Fraction("56.6")
print(f"MAE decrease {float(100 * drop / before):.1f}%  group a share {float(100 * group_a / drop):.2f}%")
print("MAE without group a (22 gaps):", *(f"{float(v / 22):.3f}" for v in other))

print("Table II. Shell, unique histograms, attainable strict minima, independent gaps")
panel = json.loads((DATA / "site_panel.json").read_text())
summary = []
for row in panel["shared_site_function"]:
    if row["inputs"] != "full":
        continue
    shell = row["shells"]
    tied = {i for pair in row["tied_pairs"] for i in pair}
    # A separating energy at shell three still works when additional sites are ignored.
    witnesses = panel["within_composition_winners"][str(min(shell, 3))]
    strict = len(witnesses["strict_targets"])
    unique = panel["cells"] - len(tied)
    assert strict == witnesses["strict_count"] <= unique
    summary.append((shell, unique, strict, row["rank_all"]))
    print(*summary[-1])
assert summary == [
    (1, 314, 308, 151), (2, 364, 361, 283), (3, 390, 390, 365),
    (4, 390, 390, 365), (5, 390, 390, 377), (6, 390, 390, 383),
]
