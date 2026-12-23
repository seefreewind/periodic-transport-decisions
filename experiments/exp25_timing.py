"""Interleaved complete runs. The same runs supply component timing samples."""

import csv
from time import perf_counter
import numpy as np
from exp25_design import CASES, GRIDS, SCALES, OUT
from temporal_homog.receptor import solve
from temporal_homog.goal_screen import norm
from temporal_homog.split_screen import select

BASE = {"fine": [], "joint": [1, 0], "split": [1, 0, 3], "band": [1], "medium": [1]}


def save(name, rows):
    with (OUT / f"exp25_{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def batch(c, m):
    t = c.period * np.arange(33)
    a = np.zeros((4, 6))
    b = np.zeros_like(a)
    curves = {}
    times = {}

    def calc(j):
        n, k = GRIDS[j]
        start = perf_counter()
        x = solve(c, n, k)
        y = solve(c, n, k, average=True)
        a[j] = norm(y - x, t)
        b[j] = norm(x, t)
        times[j] = perf_counter() - start
        curves[j] = (y, x)

    for j in BASE[m]:
        calc(j)
    f, d = select(a, b, 0.1, m, SCALES[m])
    if f[0]:
        calc(2)
        d[0] = a[2] <= 0.1 * b[2]
    return int(f[0]), d[0], curves, times


def run():
    rng = np.random.default_rng(250)
    rows = []
    comp = []
    archive = {}
    for i, c in enumerate(CASES):
        runs = {m: [] for m in SCALES}
        grids = [[] for _ in GRIDS]
        values = {}
        decisions = {}
        for rep in range(4):
            for m in rng.permutation(list(SCALES)):
                start = perf_counter()
                flag, d, curves, times = batch(c, m)
                dt = perf_counter() - start
                if rep:
                    runs[m].append(dt)
                    for j, v in times.items():
                        grids[j].append(v)
                    np.testing.assert_equal(d, decisions[m][1])
                decisions[m] = (flag, d)
                values.update(curves)
        for m, (flag, d) in decisions.items():
            rows.append(
                dict(
                    flow=i,
                    method=m,
                    refined=flag,
                    seconds=np.median(runs[m]),
                    r1=runs[m][0],
                    r2=runs[m][1],
                    r3=runs[m][2],
                    **{f"s{j}": int(v) for j, v in enumerate(d)},
                )
            )
        for j, g in enumerate(grids):
            comp.append(dict(flow=i, grid=j, seconds=np.median(g), samples=len(g)))
        archive[f"flow{i}"] = np.array([values[j] for j in range(4)])
        print(i, flush=True)
    save("timing", rows)
    save("components", comp)
    np.savez_compressed(OUT / "exp25_curves.npz", **archive)


if __name__ == "__main__":
    run()
