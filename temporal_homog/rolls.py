"""Alternation between one roll and two vertically stacked rolls."""

import numpy as np
from scipy import sparse
from .receptor import receiver
from .gyre import stepper


def stream(c, n, mode):
    if mode not in (1, 2):
        raise ValueError("mode must be 1 or 2")
    x = np.arange(2 * n + 1) / n
    y = np.arange(n + 1) / n
    psi = (
        c.amplitude
        / (mode * np.pi)
        * np.outer(np.sin(mode * np.pi * y), np.sin(np.pi * x / 2))
    )
    psi[[0, -1], :] = 0
    psi[:, [0, -1]] = 0
    return psi


def operator(c, n, mode):
    psi = stream(c, n, mode)
    ids = np.arange(2 * n * n).reshape(n, 2 * n)
    a = np.r_[ids[:, :-1].ravel(), ids[:-1].ravel()]
    b = np.r_[ids[:, 1:].ravel(), ids[1:].ravel()]
    v = (
        n
        * n
        * 0.5
        * np.r_[
            np.diff(psi, axis=0)[:, 1:-1].ravel(), -np.diff(psi, axis=1)[1:-1].ravel()
        ]
    )
    d = c.D * n * n
    loss = np.zeros_like(ids, dtype=float)
    loss[-1, c.faces(n)] = c.D * c.beta * n / (1 + c.beta / (2 * n))
    mat = sparse.coo_matrix(
        (np.r_[d + v, d - v], (np.r_[b, a], np.r_[a, b])), shape=(ids.size, ids.size)
    ).tocsc()
    mat.setdiag(-d * np.bincount(np.r_[a, b]) - loss.ravel())
    return mat


def solve(c, n, k, average=False, forward=False):
    if k < 2 or k % 2:
        raise ValueError("even steps required")
    F, w, initial = receiver(c, n)
    mats = [operator(c, n, j) for j in (1, 2)]
    if average:
        mats = [0.5 * (mats[0] + mats[1])]
    if not forward:
        mats = [op.T.tocsc() for op in reversed(mats)]
    ops = [stepper(G, c.period / k, "sdirk" if forward else "cn") for G in mats]
    v = F.T if forward else w
    y = [initial]
    for _ in range(c.cycles()):
        for op in ops:
            for _ in range(k // len(ops)):
                v = op(v)
        y.append(w @ v if forward else F @ v)
    return np.array(y).T
