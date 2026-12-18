"""Audit Table III. Only --run SETTING CELL starts an electronic calculation."""

import argparse
from ast import literal_eval
from hashlib import sha256
from decimal import Decimal as D
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / "data" / (name + ".json")).read_text())


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def table(text, title):
    lines = text.split(title, 1)[1].split("\n\n", 1)[0].splitlines()[3:]
    return [[v.strip() for v in line.split("|")[1:-1]] for line in lines]


def audit(row, cell, den, log):
    key = row["setting"] + "-" + row["id"]
    path = ROOT / "logs" / (key + ".txt")
    assert digest(path) == log["clean_log_sha256"]
    text = path.read_text()
    atoms = cell["atoms"]
    mesh = cell["meshes"][row["mesh"]]
    points = literal_eval(
        text.split("kpts=KPoints(kpts=array(", 1)[1].split(")),", 1)[0]
    )
    assert len(points) == row["bz"]
    for k, vec in zip(points, mesh["full"], strict=True):
        assert all(abs(x - y / den) < 5.001e-9 for x, y in zip(k, vec, strict=True))
    for field in (
        "eigensolver=PPCG(",
        "xc=XC(name='PBE')",
        "spinpol=False",
        "charge=0.0",
        "maxiter=120",
        "nbands=272",
        "mode=PW(ecut=%.1f)" % row["cutoff_ev"],
        "Occupations(name='fermi-dirac', width=%s)" % row["width_ev"],
        "Number of IBZ points: %s\n" % row["ibz"],
        "Valence electrons: 436.0",
        "Converged in %s steps" % row["scf"],
    ):
        assert field in text, (key, field)
    assert (
        literal_eval(re.search(r"convergence=(\{[^}]+\})", text)[1])
        == read("electronic")["scf"]
    )
    assert (
        list(map(int, re.search(r"Grid points: \[([ 0-9]+)\]", text)[1].split()))
        == row["grid"]
    )

    # Verify printed coordinates modulo the supercell via integer cofactors.
    def half(r):
        scale = read("electronic")["a_ang"] / 2
        out = tuple(round(float(x) / scale) for x in r)
        assert all(abs(float(x) - scale * y) < 5.001e-7 for x, y in zip(r, out))
        return out

    basis = list(map(half, atoms["cell_ang"]))
    assert [
        half(r[1:4]) for r in table(text, "Unit cell  # Å") if r[0] == "yes"
    ] == basis

    def det(a, b, c):
        return sum(a[j] * (b[j - 2] * c[j - 1] - b[j - 1] * c[j - 2]) for j in range(3))

    v = abs(det(*basis))
    assert v == 64
    for i, (r, z, p) in enumerate(
        zip(
            table(text, "Atoms  # Å, Bohr magnetons"),
            atoms["species"],
            atoms["positions_ang"],
            strict=True,
        )
    ):
        assert (int(r[0]), r[1]) == (i, z)
        d = [x - y for x, y in zip(half(r[2:5]), half(p))]
        assert all(det(d, basis[j - 1], basis[j - 2]) % v == 0 for j in range(3))
    steps = [x for x in text.splitlines() if x.startswith("|iter:")]
    assert len(steps) == row["scf"]
    for i, x in enumerate(steps, 1):
        assert int(x.split("|")[1][5:]) == i
    a, b, c = [s.strip() for s in steps[-1].split("|")[3:6]]
    assert all(x.endswith("c") for x in (a, b, c))
    assert D(b[:-1]) <= D("-7.40") and D(c[:-1]) <= D("-5.00")
    last = [D(x.split("|")[3].strip().rstrip("c")) for x in steps[-3:]]
    assert max(last) - min(last) <= D("0.000873")
    for label, f in [("Free energy", "free_ev"), ("Extrapolated", "energy_ev")]:
        (val,) = re.findall(r"^ +" + label + r": +(-?\d+\.\d+)$", text, re.M)
        assert abs(D(val) - D(str(row[f]))) <= D("0.00000050001")
        if f == "energy_ev":
            assert D(val) == last[-1]
    print(key, len(steps), b, c, row["grid"], row["energy_ev"], row["free_ev"])


def prepare(data, row, cell, den, dest=None):
    import ase
    import gpaw
    import gpaw_data
    import numpy as np
    from gpaw import GPAW, PW
    from gpaw.mpi import world
    from gpaw.new.brillouin import BZPoints
    from gpaw.new.symmetry import create_symmetries_object
    from gpaw.new.builder import calc_gpts
    from ase.units import Ha

    versions = {
        "gpaw": gpaw.__version__,
        "ase": ase.__version__,
        "gpaw-data": gpaw_data.__version__,
    }
    assert versions == data["versions"] and world.size == 1, versions
    setup = gpaw_data.datapath()
    gpaw.setup_paths[:] = [str(setup)]
    assert all(
        digest(setup / (s + ".PBE.gz")) == v for s, v in data["paw_sha256"].items()
    )
    a = cell["atoms"]
    atoms = ase.Atoms(
        a["species"],
        positions=a["positions_ang"],
        cell=a["cell_ang"],
        pbc=True,
        magmoms=[0.0] * 32,
    )
    sym = create_symmetries_object(atoms)
    assert sym.symmorphic
    mesh = cell["meshes"][row["mesh"]]
    k = np.array(mesh["full"]) / den
    reduced = BZPoints(k).reduce(sym, comm=world, strict=True)
    np.testing.assert_allclose(
        reduced.kpt_kc, np.array(mesh["irreducible"]) / den, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        reduced.weight_k, np.array(mesh["multiplicities"]) / len(k), atol=1e-12, rtol=0
    )
    grid = calc_gpts(
        "pw",
        None,
        atoms.cell,
        atoms.pbc,
        sym,
        interpolation="fft",
        ecut=row["cutoff_ev"] / Ha,
    )
    np.testing.assert_array_equal(grid, row["grid"])
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=False)
    atoms.calc = GPAW(
        legacy_gpaw=False,
        mode=PW(row["cutoff_ev"]),
        xc="PBE",
        spinpol=False,
        charge=0,
        nbands=row["bands"],
        eigensolver="ppcg",
        kpts=k,
        symmetry={"point_group": True, "time_reversal": True, "symmorphic": True},
        occupations={"name": "fermi-dirac", "width": row["width_ev"]},
        convergence=data["scf"].copy(),
        maxiter=120,
        txt=None if dest is None else str(dest / "gpaw.txt"),
    )
    if dest is None:
        print("Prepared", row["setting"], row["id"], "without SCF")
        return
    energy = float(atoms.get_potential_energy())
    free = float(atoms.get_potential_energy(force_consistent=True))
    out = dict(
        setting=row["setting"],
        id=row["id"],
        energy_ev=energy,
        free_ev=free,
        grid=list(map(int, atoms.calc.get_number_of_grid_points())),
        scf=int(atoms.calc.get_number_of_iterations()),
    )
    (dest / "result.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument(
        "--prepare", action="store_true", help="Validate GPAW inputs without an SCF run"
    )
    select.add_argument(
        "--run",
        nargs=2,
        metavar=("SETTING", "CELL"),
        help="Start one full fixed-geometry SCF calculation",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    for s in (ROOT / "SHA256SUMS").read_text().splitlines():
        h, p = s.split("  ", 1)
        assert digest(ROOT / p) == h, p
    data = read("electronic")
    inputs = read("inputs")
    den = inputs["denominator"]
    logs = read("logs")
    rows = {(r["setting"], r["id"]): r for r in data["rows"]}
    assert len(rows) == 12 and sum(r["scf"] for r in rows.values()) == 170
    subprocess.run([sys.executable, "-B", ROOT / "check_cells.py", ROOT], check=True)
    print("Setting-cell steps log10(eigen) log10(density) grid E(eV/cell) F(eV/cell)")
    for (s, c), row in rows.items():
        audit(row, inputs["cells"][c], den, logs[s + "-" + c])
    if args.run:
        s, c = args.run
        if (s, c) not in rows:
            parser.error("Choose h8, g8, h12, g12, wh12 or ch12 and A or B")
        prepare(
            data,
            rows[s, c],
            inputs["cells"][c],
            den,
            Path.cwd() / ("new-" + s + "-" + c),
        )
    elif args.prepare:
        for (_, c), row in rows.items():
            prepare(data, row, inputs["cells"][c], den)


if __name__ == "__main__":
    main()
