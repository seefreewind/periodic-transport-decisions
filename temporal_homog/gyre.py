"""Alternating double gyres on [0,2] x [0,1]. Cell-centered conservative FV."""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

SOURCES = ((0.45, 0.3), (0.45, 0.8), (0.95, 0.55), (1.3, 0.25), (1.5, 0.7), (1.65, 0.9))


@dataclass(frozen=True)
class Gyre:
    period: float
    amplitude: float
    D: float = 0.04
    beta: float = 2.0
    horizon: float = 4.0

    def cycles(self):
        k = round(self.horizon / self.period)
        if k < 1 or not np.isclose(k * self.period, self.horizon):
            raise ValueError("whole cycles required")
        return k


def grid(c, n):
    if n % 4:
        raise ValueError("align receptor")
    x, y = np.meshgrid((np.arange(2 * n) + 0.5) / n, (np.arange(n) + 0.5) / n)

    def pulse(x, y, a, b):
        return np.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * 0.14**2))

    F = np.stack([pulse(x, y, *v).ravel() for v in SOURCES])
    mask = (x[-1] > 1.25) & (x[-1] < 1.75)
    obs = np.zeros_like(x)
    obs[-1, mask] = 1 / mask.sum() / (1 + c.beta / (2 * n))
    initial = []
    from scipy.special import erf

    for a, b in SOURCES:
        initial.append(
            0.14
            * np.sqrt(2 * np.pi)
            * np.exp(-0.5 * ((1 - b) / 0.14) ** 2)
            * (
                erf((1.75 - a) / (0.14 * np.sqrt(2)))
                - erf((1.25 - a) / (0.14 * np.sqrt(2)))
            )
        )
    return F, obs.ravel(), np.array(initial)


def generator(c, n, phase):
    x, y = np.meshgrid(np.arange(2 * n + 1) / n, np.arange(n + 1) / n)
    f = x + phase * 0.3 * x * (x - 2)
    psi = c.amplitude / np.pi * np.sin(np.pi * f) * np.sin(np.pi * y)
    psi[[0, -1], :] = 0
    psi[:, [0, -1]] = 0
    ids = np.arange(2 * n * n).reshape(n, -1)
    a = np.r_[ids[:, :-1].ravel(), ids[:-1].ravel()]
    b = np.r_[ids[:, 1:].ravel(), ids[1:].ravel()]
    v = (
        0.5
        * n
        * n
        * np.r_[
            np.diff(psi, axis=0)[:, 1:-1].ravel(),
            -np.diff(psi, axis=1)[1:-1, :].ravel(),
        ]
    )
    d = np.full_like(v, c.D * n * n)
    G = sparse.coo_matrix(
        (np.r_[d + v, d - v, -d, -d], (np.r_[b, a, a, b], np.r_[a, b, a, b])),
        shape=(ids.size, ids.size),
    ).tocsc()
    loss = np.zeros(ids.size)
    loss[ids[-1, 5 * n // 4 : 7 * n // 4]] = c.D * c.beta * n / (1 + c.beta / (2 * n))
    return G - sparse.diags(loss, format="csc")


def stepper(G, h, scheme):
    # CN for the adjoint, L-stable two-stage SDIRK for the forward reference.
    gamma = 0.5 if scheme == "cn" else 1 - 1 / np.sqrt(2)
    solve = splu(sparse.eye(G.shape[0], format="csc") - gamma * h * G).solve
    if scheme == "cn":
        return lambda v: 2 * solve(v) - v
    if scheme != "sdirk":
        raise ValueError(scheme)
    a = (1 - gamma) / gamma

    def step(v):
        return solve(v + a * (solve(v) - v))

    return step


def period_map(c, n, steps, forward=False, average=False):
    if steps < 2 or steps % 2:
        raise ValueError("even step count")
    mats = [generator(c, n, j) for j in (1, -1)]
    if average:
        mats = [(mats[0] + mats[1]) * 0.5]
    if not forward:
        mats = [G.T.tocsc() for G in reversed(mats)]
    ops = [stepper(G, c.period / steps, "sdirk" if forward else "cn") for G in mats]

    def advance(v):
        for op in ops:
            for _ in range(steps // len(ops)):
                v = op(v)
        return v

    return advance


def direct(c, n, steps, forward=False, average=False):
    F, w, initial = grid(c, n)
    advance = period_map(c, n, steps, forward, average)
    z = F.T if forward else w
    values = [initial]
    for _ in range(c.cycles()):
        z = advance(z)
        values.append(w @ z if forward else F @ z)
    return np.array(values).T


def reduced(c, n, steps, tol=0.02):
    """Arnoldi approximation to all period powers, with a contraction residual bound.

    Certificates are relative to the discrete CN map only. On exhaustion the
    projected history includes the final residual direction, so it is exact
    in exact arithmetic.
    """
    if not 0 < tol < 1:
        raise ValueError("invalid tolerance")
    from .goal_screen import norm

    F, w, initial = grid(c, n)
    advance = period_map(c, n, steps)
    N = c.cycles()
    if N <= 8:
        z = w
        vals = [initial]
        for j in range(N):
            z = advance(z)
            vals.append(F @ z)
        return np.array(vals).T, N, 0.0
    t = np.arange(N + 1) * c.period
    V = np.zeros((N + 1, len(w)))
    H = np.zeros((N + 1, N))
    scale = np.linalg.norm(w)
    V[0] = w / scale
    for j in range(N):
        v = advance(V[j])
        m = j + 1
        for _ in range(2):
            proj = V[:m] @ v
            H[:m, j] += proj
            v -= proj @ V[:m]
        h = H[m, j] = np.linalg.norm(v)
        if h > 0:
            V[m] = v / h
        if m < N and m % 4 and h > 0:
            continue
        Y = np.zeros((m + 1, N + 1))
        Y[0, 0] = scale
        for l in range(N):
            Y[:, l + 1] = H[: m + 1, :m] @ Y[:m, l]
        if m == N:
            pred = (F @ V[: m + 1].T) @ Y
            pred[:, 0] = initial
            return pred, m, 0.0
        pred = (F @ V[:m].T) @ Y[:m]
        pred[:, 0] = initial
        radius = norm(np.cumsum(np.abs(Y[m])), t) * np.linalg.norm(F, axis=1)
        den = norm(pred, t) - radius
        if np.all(den > 0) and np.all(radius <= tol * den):
            return pred, m, float(np.max(radius / den))
    raise RuntimeError("empty horizon")
