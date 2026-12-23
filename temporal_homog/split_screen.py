"""Signed margin g=a-tol*b, ordered small, medium, fine, bridge, reverse, reference."""

from itertools import product
import numpy as np


def defects(g, method):
    if method == "joint":
        return np.stack([g[1] - g[0]])
    if method in ("split", "reverse"):
        j = 3 if method == "split" else 4
        return np.stack([g[1] - g[j], g[j] - g[0]])
    raise ValueError(method)


def select(a, b, tol, method, scale):
    """Return batch fallback flags and decisions for scalar or vector tolerances."""
    h = np.asarray(tol)[..., None]
    g = a[:, None, :] - b[:, None, :] * h.reshape(-1, 1)
    if method == "band":
        eta = scale * b[1]
    elif method in ("medium", "fine"):
        eta = None
    else:
        eta = scale * np.abs(defects(g, method)).sum(axis=0)
    if eta is None:
        refine = np.full(g.shape[1], method == "fine")
    else:
        refine = np.any(abs(g[1]) <= eta, axis=-1)
    choice = np.where(refine[:, None], g[2], g[1]) <= 0
    return refine, choice


def edges(a, b, method, scale, lo=0.05, hi=0.15):
    """Enumerate all signed linear branches of the absolute-value inequalities."""
    e = a / b
    roots = [e.ravel(), np.array([lo, hi])]
    if method == "band":
        roots.extend([e[1] - scale, e[1] + scale])
    elif method not in ("medium", "fine"):
        da, db = defects(a, method), defects(b, method)
        for signs in product((-scale, scale), repeat=len(da)):
            num = a[1] + signs @ da
            den = b[1] + signs @ db
            roots.append(num[den != 0] / den[den != 0])
    return np.unique(np.clip(np.concatenate(roots), lo, hi))


def evaluate(a, b, method, scale):
    bounds = edges(a, b, method, scale)
    h = (bounds[:-1] + bounds[1:]) / 2
    w = np.diff(bounds) / 0.1
    refine, d = select(a, b, h, method, scale)
    fine = a[2] <= h[:, None] * b[2]
    ref = a[-1] <= h[:, None] * b[-1]
    point, p = select(a, b, 0.1, method, scale)
    return dict(
        fallback=w @ refine,
        cn=w @ (d != fine).mean(axis=1),
        ref=w @ (d != ref).mean(axis=1),
        fallback10=int(point[0]),
        cn10=int(np.sum(p[0] != (a[2] <= 0.1 * b[2]))),
        ref10=int(np.sum(p[0] != (a[-1] <= 0.1 * b[-1]))),
    )
