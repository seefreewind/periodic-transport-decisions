"""Post hoc resolution check on all four D=.006, A=2.2 configurations.
Evaluate the original frozen decisions against doubled CN resolution.
"""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from exp25_design import CASES, OUT, SCALES
from exp25_timing import save
from temporal_homog.goal_screen import norm
from temporal_homog.receptor import solve
from temporal_homog.split_screen import evaluate


def refined(i):
    c = CASES[i]
    curves = np.stack([solve(c, 128, 64, average=v) for v in (True, False)])
    print(i, flush=True)
    return f"flow{i}", curves


def check(indices):
    arc = np.load(OUT / "exp25_curves.npz")
    extra = np.load(OUT / "exp25_refined.npz")
    rows = []
    for i in indices:
        key = f"flow{i}"
        t = CASES[i].period * np.arange(33)
        curves = np.concatenate([arc[key], extra[key][None]])
        a = norm(curves[:, 0] - curves[:, 1], t)
        b = norm(curves[:, 1], t)
        e = a / b
        for m, s in {**SCALES, "medium": 0.0}.items():
            r = evaluate(a, b, m, s)
            rows.append(
                dict(
                    flow=i,
                    method=m,
                    vs_refined=r["ref"],
                    miss10=r["ref10"],
                    max_shift=max(abs(e[-1] - e[2])),
                    max_curve_change=max(norm(curves[2, 1] - curves[-1, 1], t) / b[-1]),
                )
            )
    save("refined", rows)


if __name__ == "__main__":
    indices = [i for i, c in enumerate(CASES) if c.D == 0.006 and c.amplitude == 2.2]
    with ProcessPoolExecutor(2) as pool:
        np.savez_compressed(
            OUT / "exp25_refined.npz", **dict(pool.map(refined, indices))
        )
    check(indices)
