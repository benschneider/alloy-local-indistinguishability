"""Reproduce the worst-case training-label perturbations in Appendix B3.

Use the rational normal equations in refit.py, which checks the BA10-18 digest.
"""

import argparse
from fractions import Fraction as F
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Original compressed BA10-18 ZIP")
    args = parser.parse_args()
    if not __debug__ or sys.version_info < (3, 11):
        parser.error("Use Python 3.11+ without -O")
    os.environ["BA10_ZIP"] = str(args.dataset.resolve(strict=True))
    from refit import labels, fit, candidates, dot, SIZE

    train = [(n, x, y) for n, x, y in labels() if n < 8]
    assert len(train) == 241
    ridge = F(1, 10000)
    weights = dict.fromkeys(range(1, 8), F(1))
    beta = fit(train, weights, ridge)
    b, c, d, _, _ = candidates()
    for name, target, expected in (("C16", c, "0.137051"), ("D", d, "0.115509")):
        diff = [t - u for t, u in zip(target, b, strict=True)]
        assert not any(diff[:4])
        gap = dot(diff, beta)
        # G u = diff, where G is the regularized normal matrix.
        mat = [
            [
                sum(x[i] * x[j] for _, x, _ in train) + (ridge if i == j and i else 0)
                for j in range(SIZE)
            ]
            + [diff[i]]
            for i in range(SIZE)
        ]
        for j in range(SIZE):
            for i in range(j + 1, SIZE):
                factor = mat[i][j] / mat[j][j]
                mat[i] = [a - factor * b0 for a, b0 in zip(mat[i], mat[j])]
        u = [F(0)] * SIZE
        for j in reversed(range(SIZE)):
            u[j] = (mat[j][-1] - dot(mat[j][:-1], u)) / mat[j][j]
        w = [dot(x, u) for n, x, y in train]
        assert gap == sum(wi * y for wi, (_, _, y) in zip(w, train)) > 0
        # Keep the two pure endpoints fixed. The triangle inequality gives a
        # lower bound on the largest perturbation, achieved by the signs below.
        active = [wi if x[1] not in (0, 1) else F(0) for wi, (_, x, _) in zip(w, train)]
        assert sum(x[1] in (0, 1) for _, x, _ in train) == 2
        eps = gap / sum(map(abs, active))
        perturbed = [
            (n, x, y - eps * ((wi > 0) - (wi < 0)))
            for wi, (n, x, y) in zip(active, train)
        ]
        assert dot(diff, fit(perturbed, weights, ridge)) == 0
        assert f"{float(1000 * eps):.6f}" == expected
        print(
            name,
            "minus B in meV/atom",
            float(1000 * gap),
            "minimal maximum absolute label shift in meV/atom",
            float(1000 * eps),
            "exact refitted difference",
            0,
        )


if __name__ == "__main__":
    main()
