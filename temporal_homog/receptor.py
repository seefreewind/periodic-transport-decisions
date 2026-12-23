"""Variable, face-aligned Robin patch for the alternating gyre."""

from dataclasses import dataclass, replace
import numpy as np
from scipy import sparse
from scipy.special import erf
from .gyre import Gyre, SOURCES, grid, generator, stepper


@dataclass(frozen=True)
class Patch(Gyre):
    center: float = 1.5
    width: float = 0.5

    def faces(self, n):
        ends = n * (self.center + np.array([-0.5, 0.5]) * self.width)
        l, r = np.rint(ends).astype(int)
        if not 0 <= l < r <= 2 * n or not np.allclose(ends, [l, r], rtol=0, atol=1e-12):
            raise ValueError("patch must align with boundary faces")
        return slice(l, r)


def receiver(c, n):
    F = grid(c, n)[0]
    w = np.zeros((n, 2 * n))
    w[-1, c.faces(n)] = 1 / (n * c.width * (1 + c.beta / (2 * n)))
    a, b = np.array(SOURCES).T
    s = 0.14
    z = (c.center - a) / (s * np.sqrt(2))
    h = c.width / (2 * s * np.sqrt(2))
    initial = (
        s
        * np.sqrt(np.pi / 2)
        / c.width
        * np.exp(-0.5 * ((1 - b) / s) ** 2)
        * (erf(z + h) - erf(z - h))
    )
    return F, w.ravel(), initial


def operator(c, n, phase):
    loss = np.zeros((n, 2 * n))
    loss[-1, c.faces(n)] = c.D * c.beta * n / (1 + c.beta / (2 * n))
    return generator(replace(c, beta=0.0), n, phase) - sparse.diags(
        loss.ravel(), format="csc"
    )


def solve(c, n, k, average=False, forward=False):
    if k < 2 or k % 2:
        raise ValueError("even steps required")
    F, w, initial = receiver(c, n)
    mats = [operator(c, n, p) for p in (1, -1)]
    if average:
        mats = [0.5 * (mats[0] + mats[1])]
    if not forward:
        mats = [G.T.tocsc() for G in reversed(mats)]
    ops = [stepper(G, c.period / k, "sdirk" if forward else "cn") for G in mats]
    v = F.T if forward else w
    y = [initial]
    for _ in range(c.cycles()):
        for op in ops:
            for _ in range(k // len(ops)):
                v = op(v)
        y.append(w @ v if forward else F @ v)
    return np.array(y).T
