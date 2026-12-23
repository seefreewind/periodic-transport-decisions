"""Replay decisions from archived observations only. Run with Python 3.11+ and NumPy 2."""

import numpy as np
from analysis import out, radius, read, uncovered
from temporal_homog.split_screen import edges, select, evaluate


def check(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)


def norm(x):
    # Common sample spacing cancels from each decision, including calibration.
    return np.sqrt(np.trapezoid(x * x, axis=-1))


def margins(z, clip=False):
    z = z.copy()
    if clip:
        z[[0, 3]] = np.maximum(z[[0, 3]], 0)
    b = norm(z[:, 1])
    assert (b > 0).all()
    return norm(z[:, 0] - z[:, 1]), b


def compare(data, l, h, method, scale, pe=False):
    rows = []
    for i, (a, b, t) in enumerate(data):
        w = scale * (peclet[i] if pe else 1)
        z = edges(a, b, method, w, l, h)
        u = (z[1:] + z[:-1]) / 2
        weights = np.diff(z) / (h - l)
        flag, d = select(a, b, u, method, w)
        cost = t[1] + t[2] * (weights @ flag)
        if method == "split":
            cost += t[0] + t[3]
        loss = weights @ (d != (a[2] <= u[:, None] * b[2])).mean(axis=1)
        rows.append((cost, loss))
    return np.sum(rows, axis=0) * [1, 100 / len(rows)]


def stress(data):
    for l, h in [(0.05, 0.15), (0.075, 0.125), (0.025, 0.175)]:
        target, split = compare(data, l, h, "split", 1)
        row = [target, split]
        for pe in (False, True):
            lo, hi = 0.0, 0.5
            for _ in range(55):
                w = (lo + hi) / 2
                if compare(data, l, h, "band", w, pe)[0] < target:
                    lo = w
                else:
                    hi = w
            cost, loss = compare(data, l, h, "band", hi, pe)
            check(cost, target)
            row.append(loss)
            print("scale", hi)
        print("interval", l, h, row)
        verify_row(["0" if abs(v) < 1e-12 else f"{v:.5f}" for v in row])


def verify_row(values):
    assert any(row[-len(values) :] == values for row in expected), values


def calibrate(curves):
    for clip in (False, True):
        first = {}
        for r in read("exp24_calibration.csv"):
            k = r["method"]
            v = [evaluate(*margins(z, clip), k, r["scale"]) for z in curves[:20]]
            worst = max(x["cn"] for x in v)
            if not clip:
                check(worst, r["max_cn"])
                check(np.mean([x["fallback"] for x in v]), r["refine"])
            if worst == 0:
                first.setdefault(k, r["scale"])
        print("calibration", clip, first)
        assert first["joint"] == 6 and first["split"] == 1
        if not clip:
            assert first["band"] == 0.005
            for k, w in first.items():
                assert all(evaluate(*margins(z), k, w)["cn"] == 0 for z in curves[20:])


def transfer(step, z):
    ref = np.load(out / f"exp{step}_reference.npz")
    extra = np.load(out / "exp25_refined.npz") if step == 25 else ref
    t = read(f"exp{step}_components.csv")["seconds"].reshape(16, 4)
    s = read("exp27_sources.csv")
    s = s[s["step"] == step].reshape(16, 6)
    data = []
    clipped = []
    for i, q in enumerate(z):
        v = np.concatenate((q, ref[f"flow{i}"][None]))
        assert v[[1, 2, 4]].min() >= 0
        a, b = margins(v)
        data.append((a, b, t[i]))
        for j, key in [(1, "medium"), (2, "fine"), (-1, "sdirk")]:
            check(a[j] / b[j], s[i][key])
        if i % 4 == 1:
            y, x = extra[f"flow{i}" if step == 25 else f"extra{i}"]
            check(norm(y - x) / norm(x), s[i]["refined"].astype(float))
        d = evaluate(*margins(v, True), "split", 1)
        assert d["fallback10"] == evaluate(a, b, "split", 1)["fallback10"]
        clipped.append(d["cn"])
    print("clipped", 100 * np.mean(clipped))
    policies = read("exp27_flows.csv")
    subset = policies[policies["step"] == step]
    assert len(subset) == 128
    for r in subset:
        a, b, c = data[r["flow"]]
        k = r["method"]
        d = evaluate(
            a,
            b,
            "band" if k in ("equal_cost", "pe_cost", "equal_fallback") else k,
            r["scale"],
        )
        for name, val in d.items():
            check(val, r[name])
        cost = (
            c[2] * d["fallback"]
            + c[1] * (k != "fine")
            + c[0] * (k in ("joint", "split"))
            + c[3] * (k == "split")
        )
        check(cost, r["cost"])
    m, f = s["medium"], s["fine"]
    unique = solo = shared = 0
    independent = []
    batch = []
    for x, y, c in zip(m, f, t[:, 2]):
        free, loss = uncovered(x, y, 0.005)
        unique += c * (0.1 - free)
        shared += loss
        solo += sum(
            uncovered(xx, yy, 0.005)[1] for xx, yy in zip(x[:, None], y[:, None])
        )
        independent.append(
            max(radius(xx, yy) for xx, yy in zip(x[:, None], y[:, None]))
        )
        batch.append(radius(x, y))
    repeated = np.sum(
        t[:, 2, None]
        * (np.clip(m + 0.005, 0.05, 0.15) - np.clip(m - 0.005, 0.05, 0.15))
    )
    verify_row(
        [
            f"{solo / 0.096:.5f}",
            f"{shared / 0.096:.5f}",
            f"{100 * (repeated / unique - 1):.2f}",
        ]
    )
    print(
        "sharing",
        solo / 0.096,
        shared / 0.096,
        100 * (repeated / unique - 1),
        np.where(np.subtract(independent, batch) > 1e-12),
    )
    for p in (np.ones(16), peclet):
        check(max(independent / p), max(batch / p))

    def e(y, x):
        return norm(y - x) / norm(x)

    y, x = z[:, 1].transpose(1, 0, 2, 3)
    Y, X = z[:, 2].transpose(1, 0, 2, 3)
    vals = [e(y, x), e(y, X), e(Y, x)]
    counts = [str(np.sum((v <= 0.1) != (f <= 0.1))) for v in vals]
    losses = [
        f"{1000 * np.mean(abs(np.clip(v, 0.05, 0.15) - np.clip(f, 0.05, 0.15))):.5f}"
        for v in vals
    ]
    print("paired", losses, counts)
    verify_row(losses + counts)
    stress(data)


if __name__ == "__main__":
    import json

    expected = json.loads((out / "check_values.json").read_text())
    m, f = np.array([0.16]), np.array([0.15])
    check(radius(m, f), 0)
    check(radius(m, f, True), 0.01)
    check(radius(np.array([0.08, 0.10]), np.array([0.10, 0.10])), 0.01)
    peclet = np.tile([0.9 / 0.006, 2.2 / 0.006, 0.9 / 0.032, 2.2 / 0.032], 4)
    for step in (24, 25, 27):
        t = read(f"exp{step}_timing.csv")
        check(t["seconds"], np.median([t[k] for k in ("r1", "r2", "r3")], axis=0))
        arc = np.load(out / f"exp{step}_curves.npz")
        z = np.stack([arc[f"flow{i}"] for i in range(28 if step == 24 else 16)])
        print(step, [(int((z[:, j] < 0).sum()), float(z[:, j].min())) for j in (0, 3)])
        if step == 24:
            calibrate(z)
        else:
            transfer(step, z)
