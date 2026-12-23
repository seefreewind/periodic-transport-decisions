"""Replay post hoc batch deletions and timing aggregation without transport solves.
Default mode checks both CSVs. Use --write to regenerate them in data/.
"""

import argparse
import csv
from pathlib import Path
import numpy as np
from temporal_homog.split_screen import evaluate

root = Path(__file__).resolve().parent
data = root / "data"


def read(name):
    return np.genfromtxt(
        data / name, delimiter=",", names=True, dtype=None, encoding="utf8"
    )


def band(m, f, c, width):
    """Union length per batch and source-wise disagreement on [0.05,0.15]."""

    def clip(x):
        return np.clip(x, 0.05, 0.15)

    centers = np.sort(m, axis=1)
    left, right = clip(centers - width[:, None]), clip(centers + width[:, None])
    # All intervals of one batch have equal width. Their right endpoints are sorted.
    left[:, 1:] = np.maximum(left[:, 1:], right[:, :-1])
    lo, hi = clip(np.minimum(m, f)), clip(np.maximum(m, f))
    common = np.minimum(right[:, None, :], hi[:, :, None]) - np.maximum(
        left[:, None, :], lo[:, :, None]
    )
    uncovered = hi - lo - np.maximum(0, common).sum(axis=2)
    assert uncovered.min() >= -1e-14
    return c[:, 1] + c[:, 2] * (right - left).sum(axis=1) / 0.1, 100 * np.maximum(
        0, uncovered
    ).mean(axis=1) / 0.1


def run(step):
    table = read(f"exp{step}_components.csv")
    assert np.array_equal(table["flow"], np.repeat(np.arange(16), 4))
    assert np.array_equal(table["grid"], np.tile(np.arange(4), 16))
    c = table["seconds"].reshape(16, 4)
    timing = read(f"exp{step}_timing.csv")
    totals = []
    for name, base in [
        ("band", [1]),
        ("split", [0, 1, 3]),
        ("joint", [0, 1]),
        ("fine", []),
    ]:
        s = np.sort(timing[timing["method"] == name], order="flow")
        assert np.array_equal(s["flow"], np.arange(16))
        measured = np.median([s[k] for k in ("r1", "r2", "r3")], axis=0).sum()
        cost = c[:, base].sum() + c[:, 2] @ s["refined"]
        totals.append(
            dict(
                step=step,
                method=name,
                estimate_s=cost,
                measured_s=measured,
                signed_error_pct=100 * (cost / measured - 1),
            )
        )
    with np.load(data / f"exp{step}_curves.npz") as arc:
        z = np.stack([arc[f"flow{i}"] for i in range(16)])

    def norm(x):
        return np.sqrt(np.trapezoid(x * x, axis=-1))

    a, b = norm(z[:, :, 0] - z[:, :, 1]), norm(z[:, :, 1])
    m, f = (a / b)[:, 1:3].transpose(1, 0, 2)
    source = read("exp27_sources.csv")
    s = source[source["step"] == step].reshape(16, 6)
    np.testing.assert_allclose(s["medium"], m, rtol=0, atol=1e-12)
    pe = (s["A"] / s["D"])[:, 0]
    split = [evaluate(x, y, "split", 1) for x, y in zip(a, b, strict=True)]
    costs = c[:, [0, 1, 3]].sum(axis=1) + c[:, 2] * np.array(
        [r["fallback"] for r in split]
    )
    loss = 100 * np.array([r["cn"] for r in split])
    results = []
    for omit in range(-1, 16):
        keep = np.arange(16) != omit
        target = costs[keep].sum()
        row = dict(
            step=step, omitted=omit, budget_s=target, split_pct=loss[keep].mean()
        )
        for key, p in [("global", np.ones(16)), ("pe", pe)]:
            lo, hi = 0.0, 0.15 / min(p[keep])
            for _ in range(55):
                w = (lo + hi) / 2
                if band(m, f, c, w * p)[0][keep].sum() < target:
                    lo = w
                else:
                    hi = w
            cost, L = band(m, f, c, hi * p)
            assert abs(cost[keep].sum() - target) < 1e-10
            # Cross-check union geometry against the affine breakpoint algorithm.
            for i in np.flatnonzero(keep):
                v = evaluate(a[i], b[i], "band", hi * p[i])
                assert abs(100 * v["cn"] - L[i]) < 1e-10
                assert abs(c[i, 1] + c[i, 2] * v["fallback"] - cost[i]) < 1e-10
            row[key + "_pct"] = L[keep].mean()
            row[key + "_scale"] = hi
            if step == 25 and omit == -1:
                assert np.flatnonzero(loss > 1e-10).tolist() == [9]
                if key == "pe":
                    assert np.flatnonzero(L > 1e-10).tolist() == [10]
        results.append(row)
    return totals, results


def output(filename, rows, write):
    path = data / filename
    if write:
        with path.open("w", newline="") as file:
            w = csv.DictWriter(file, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with path.open() as file:
        for expected, actual in zip(csv.DictReader(file), rows, strict=True):
            assert expected.keys() == actual.keys()
            for k, v in actual.items():
                if isinstance(v, str):
                    assert v == expected[k]
                else:
                    assert abs(v - float(expected[k])) < 1e-10


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    t, d = run(25)
    u, r = run(27)
    worst = max(t + u, key=lambda x: abs(x["signed_error_pct"]))
    assert (worst["step"], worst["method"]) == (25, "band")
    assert all(x["split_pct"] < x["global_pct"] for x in d[1:])
    assert [x["omitted"] for x in d[1:] if x["split_pct"] <= x["pe_pct"]] == [9]
    assert all(
        abs(x[k]) < 1e-10 for x in r for k in ("split_pct", "global_pct", "pe_pct")
    )
    assert d[10]["split_pct"] == 0
    output("batch_deletions.csv", d + r, args.write)
    output("timing_check.csv", t + u, args.write)
    print("Verified 32 omissions, 2 full designs and 8 timing comparisons.")
