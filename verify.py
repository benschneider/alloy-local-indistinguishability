"""Check the accompanying numerical results without network access, installation or file writes."""

import argparse
from hashlib import sha256
import json
from math import isclose
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def match(value, expected, key):
    if type(value) is not type(expected):
        raise ValueError(key)
    if isinstance(value, dict):
        if value.keys() != expected.keys():
            raise ValueError(key)
        for k in value:
            match(value[k], expected[k], f"{key}.{k}")
    elif isinstance(value, list):
        for i, (x, y) in enumerate(zip(value, expected, strict=True)):
            match(x, y, f"{key}[{i}]")
    elif isinstance(value, float):
        if not isclose(value, expected, rel_tol=1e-12, abs_tol=1e-10):
            raise ValueError((key, value, expected))
    elif value != expected:
        raise ValueError((key, value, expected))


def run(name, *args, record=None, omit=()):
    print("Checking", name, flush=True)
    result = subprocess.run(
        [sys.executable, "-E", "-B", name + ".py", *args],
        cwd=ROOT,
        stdout=subprocess.PIPE if record else None,
        check=True,
    )
    if record:
        expected = json.loads((DATA / (record + ".json")).read_bytes())
        for key in omit:
            del expected[key]
        match(json.loads(result.stdout), expected, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        help="Run the catalogue checks too, using the original BA10-18 ZIP",
    )
    parser.add_argument(
        "--sector",
        action="store_true",
        help="Also enumerate the restricted box in Appendix C6",
    )
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 11):
        parser.error("Use Python 3.11+ without -O")
    for row in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = row.split("  ", 1)
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed file: " + name)
    if args.dataset:
        source = args.dataset.resolve(strict=True)
        if (
            sha256(source.read_bytes()).hexdigest()
            != "4a262d0f70a0397dd2cc412ca721216c4c27ce708a1d57b85927e3a869c5d828"
        ):
            parser.error("Use the original BA10-18 ZIP")
        os.environ["BA10_ZIP"] = str(source)
    run("quartet", record="moments")
    run("tetrahedron", record="tetrahedron", omit=("archive", "source_sha256"))
    run("stability", record="stability")
    run("certificates")
    run("crosschecks")
    run("electronic")
    companion = ROOT / "electronic-evidence" / "data" / "electronic.json"
    if (DATA / "electronic.json").read_bytes() != companion.read_bytes():
        raise ValueError(
            "Electronic records disagree between the package and companion"
        )
    run("electronic-evidence/reproduce")
    run("response", record="response")
    if args.sector:
        run("sector")
    else:
        print("Optional axial-period sector enumeration skipped (--sector).")
    if args.dataset:
        run("survey", record="pairs")
        run("survey", "--resolution", record="resolution")
        run("cutoffs", "--source", record="cutoffs")
        run("gap_space", "--source", record="ranks")
        run("verify_ranks")
        run("panel_check", DATA / "gaps.csv", source)
        run("label_sensitivity", source)
        for name in (
            "tetrahedron",
            "quartet",
            "site_panel",
            "verify_panel",
            "fit_table",
        ):
            run(
                name,
                source,
                record={"quartet": "alloys", "verify_panel": None}.get(name, name),
            )
        for name in ("refit", "transfer"):
            run(name, record=name)
    else:
        print("Public catalogue checks skipped (--dataset).")
        run("panel_check")
    print("Requested checks passed. No electronic calculation was launched.")


if __name__ == "__main__":
    main()
