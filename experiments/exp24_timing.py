"""Measure grid components in randomized order, without concurrent solves."""

from time import perf_counter
import csv
import numpy as np
from itertools import product
from pathlib import Path
from temporal_homog.gyre import Gyre

OUT = Path(__file__).resolve().parents[1] / "results"
GRIDS = [(16, 8), (32, 16), (64, 32), (16, 16), (32, 8)]
CASES = [
    Gyre(p, a, D=d, horizon=32 * p)
    for group in [
        ((0.01, 0.02), (0.125, 0.25, 0.5), (1.2, 1.8)),
        ((0.0125, 0.0175), (0.1875, 0.375), (1.35, 1.65)),
        ((0.011, 0.019), (0.15625, 0.4375), (1.3, 1.7)),
    ]
    for d, p, a in product(*group)
]
from temporal_homog.gyre import direct
from temporal_homog.goal_screen import norm


def save(name, rows):
    with (OUT / f"exp24_{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def run():
    rng = np.random.default_rng(240)
    data = {}
    rows = []
    for i, c in enumerate(CASES):
        t = c.period * np.arange(33)
        times = [[] for _ in GRIDS]
        curves = np.empty((len(GRIDS), 2, 6, 33))
        for rep in range(4):
            for j in rng.permutation(len(GRIDS)):
                n, k = GRIDS[j]
                start = perf_counter()
                b = direct(c, n, k, average=True)
                x = direct(c, n, k)
                norm(b - x, t)
                norm(x, t)
                dt = perf_counter() - start
                if rep:
                    times[j].append(dt)
                curves[j] = [b, x]
        data[f"flow{i}"] = curves
        for j, (n, k) in enumerate(GRIDS):
            rows.append(
                dict(
                    flow=i,
                    grid=j,
                    n=n,
                    steps=k,
                    seconds=np.median(times[j]),
                    r1=times[j][0],
                    r2=times[j][1],
                    r3=times[j][2],
                )
            )
        print(i, flush=True)
    save("timing", rows)
    np.savez_compressed(OUT / "exp24_curves.npz", **data)


if __name__ == "__main__":
    run()
