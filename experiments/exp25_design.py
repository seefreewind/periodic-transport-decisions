"""Frozen Step 24 transfer. Continuous 5-15% and timed 10%, no tuning.
Factorial patch location, width, diffusivity, stroke. 32 cycles, 6 sources.
Compare CN decisions and independent SDIRK, measure all four methods.
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import numpy as np
from temporal_homog.receptor import Patch, solve

OUT = Path(__file__).resolve().parents[1] / "results"
CASES = [
    Patch(0.25, a, D=d, horizon=8, center=x, width=w)
    for x, w, d, a in product((0.5, 1.5), (0.25, 0.75), (0.006, 0.032), (0.9, 2.2))
]
SCALES = {"fine": 0.0, "joint": 6.0, "split": 1.0, "band": 0.005}
GRIDS = [(16, 8), (32, 16), (64, 32), (16, 16)]


def reference(i):
    c = CASES[i]
    data = np.stack([solve(c, 64, 32, True, True), solve(c, 64, 64, False, True)])
    print(i, flush=True)
    return f"flow{i}", data


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        np.savez_compressed(
            OUT / "exp25_reference.npz", **dict(pool.map(reference, range(len(CASES))))
        )
