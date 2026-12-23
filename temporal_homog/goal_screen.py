"""One-sided test for full-horizon relative curve error from a short pilot."""

import numpy as np


def norm(y, t):
    return np.sqrt(np.trapezoid(y * y, t, axis=-1))


def screen(t, model, pilot, radius, tol):
    """Positive margin excludes a relative L2 fit within tol if the pilot ball holds.

    The prefix ends at a grid node. Use its own trapezoidal weights, leaving
    the remaining endpoint weight in the unknown suffix. No suffix data required.
    """
    t, m, p = map(lambda a: np.asarray(a, float), (t, model, pilot))
    if (
        m.ndim != 1
        or p.ndim != 1
        or not 2 <= len(p) <= len(m)
        or t.shape != m.shape
        or any(not np.isfinite(v).all() for v in (m, p, t))
        or not np.all(np.diff(t) > 0)
        or not 0 < tol < 1
        or not np.isfinite(radius)
        or radius < 0
    ):
        raise ValueError("invalid curve, radius or tolerance")
    scale = norm(m, t)
    if scale == 0:
        raise ValueError("zero model norm")
    a = 1 - tol**2
    return (norm(a * p - m[: len(p)], t[: len(p)]) - a * radius) / scale - tol
