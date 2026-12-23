"""Frozen transfer protocol. Change only the streamfunctions from Step 25.
Primary: uniform 5-15% CN disagreement, split vs maximum global band
at same estimated cost, then secondary SDIRK, equal fallback, and 10%.
Additional budget-matched comparator: band half-width proportional to A/D.
Double CN resolution for every D=.006,A=2.2 batch, independent of outcomes.
No calibration from new fine-grid labels.
"""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from exp25_design import CASES, GRIDS, SCALES, OUT
from temporal_homog.rolls import solve


def reference(i):
    c = CASES[i]
    ans = {
        f"flow{i}": np.stack(
            [solve(c, 64, 32, True, True), solve(c, 64, 64, False, True)]
        )
    }
    if c.D == 0.006 and c.amplitude == 2.2:
        ans[f"extra{i}"] = np.stack([solve(c, 128, 64, True), solve(c, 128, 64)])
    print(i, flush=True)
    return ans


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        np.savez_compressed(
            OUT / "exp27_reference.npz",
            **{
                k: v
                for ans in pool.map(reference, range(len(CASES)))
                for k, v in ans.items()
            },
        )
