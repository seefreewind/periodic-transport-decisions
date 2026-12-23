"""Rebuild article figures and derived statistics from frozen data. No PDE solves."""

from pathlib import Path
import os
import csv
import numpy as np

here = Path(__file__).resolve().parent
root = here
out = here / "data"
os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

plt.rcParams.update(
    {
        "font.size": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 9,
        "axes.labelcolor": "#263341",
        "axes.edgecolor": "#546272",
        "axes.axisbelow": True,
    }
)
blue = "#006d77"
orange = "#bc4926"
ink = "#29394b"
gold = "#9a700d"


def read(file):
    return np.genfromtxt(
        out / file, delimiter=",", dtype=None, names=True, encoding="utf8"
    )


def save(fig, name):
    (here / "figures").mkdir(exist_ok=True)
    fig.savefig(
        here / "figures" / f"{name}.png", dpi=500, bbox_inches="tight", pad_inches=0.06
    )
    plt.close(fig)


def thresholds(m, f, lo=0.05, hi=0.15):
    return np.array([np.clip(x, lo, hi) for x in (m, f)])


def radius(m, f, pointwise=False):
    """Farthest distance of a flip interval from the nearest medium error."""
    p = np.sort(m)
    knots = 0.5 * (p[1:] + p[:-1])
    r = 0.0
    for j, (x, y) in enumerate(zip(*thresholds(m, f), strict=True)):
        l, u = sorted([x, y])
        if u <= l and not (pointwise and min(m[j], f[j]) <= l < max(m[j], f[j])):
            continue
        points = np.r_[l, u, knots[(knots > l) & (knots < u)]]
        r = max(r, abs(points[:, None] - p).min(axis=1).max())
    return r


def uncovered(m, f, w):
    bands = sorted(zip(m - w, m + w, strict=True))

    def length(l, u):
        current = l
        total = 0
        for a, b in bands:
            if current >= u:
                break
            total += max(0, min(a, u) - current)
            current = max(current, b)
        return total + max(0, u - current)

    return length(0.05, 0.15), sum(
        length(*sorted([x, y])) for x, y in zip(*thresholds(m, f), strict=True)
    )


def budget(z, times, policy):
    m = z["medium"].reshape(16, 6)
    f = z["fine"].reshape(16, 6)
    p = (z["A"] / z["D"]).reshape(16, 6)[:, 0] if policy == "Pe" else np.ones(16)
    r = max(radius(x, y) / k for x, y, k in zip(m, f, p, strict=True))

    def score(w):
        gaps = np.array(
            [uncovered(x, y, k * w) for x, y, k in zip(m, f, p, strict=True)]
        )
        cost = sum(times[:, 1] + times[:, 2] * (1 - gaps[:, 0] / 0.1))
        return cost, gaps[:, 1].sum() / 9.6

    assert score(r)[1] < 1e-12 and score(0.999999 * r)[1] > 0
    return r, score(r)[0], np.array([score(w) for w in np.linspace(0, r, 201)])


def run():
    src = read("exp27_sources.csv")
    summary = read("exp27_summary.csv")
    flows = read("exp27_flows.csv")
    labels = ["Double gyre", "Switching rolls"]
    fig, ax = plt.subplots(2, 1, figsize=(6.7, 3.7), layout="constrained")
    fig2, ay = plt.subplots(2, 1, figsize=(6.9, 5.3), layout="constrained")
    fig3, az = plt.subplots(
        1, 2, figsize=(7.1, 3.25), layout="constrained", sharey=True
    )
    rows = []
    for k, step in enumerate([25, 27]):
        z = src[src["step"] == step]
        assert np.all(z["flow"] == np.repeat(np.arange(16), 6)) and np.all(
            z["source"] == np.tile(np.arange(6), 16)
        )
        m, f = thresholds(z["medium"], z["fine"])
        d = f - m
        h = z[np.isfinite(z["refined"])]
        assert len(h) == 24
        print(
            step,
            "flips",
            [(int(sum(abs(d) > w))) for w in (0, 0.001, 0.005)],
            sum(d > 0),
            sum(d < 0),
            "weighted",
            1000 * abs(d).mean(),
            1000 * np.maximum(d, 0).mean(),
        )
        for target in ["sdirk", "refined"]:
            print(
                "subset",
                target,
                1000 * np.mean(abs(np.diff(thresholds(h["fine"], h[target]), axis=0))),
            )
        ex = z[(z["flow"] == 9) & (z["source"] == 1)][0]
        a = ax[k]
        a.set_title(("a   ", "b   ")[k] + labels[k])
        a.set(xlim=(5, 15), ylim=(-0.18, 1.04), yticks=[], xticks=np.arange(5, 16))
        a.axvspan(100 * ex["medium"], 100 * ex["fine"], color="#f9e4d6", alpha=1)
        a.axvline(10, ls="--", color="#616a71", lw=1)
        a.text(10.10, 0.83, "10% test", fontsize=8)
        for j, (field, name, col) in enumerate(
            [
                ("medium", "Medium", orange),
                ("fine", "Fine", blue),
                ("refined", "Doubled", ink),
            ]
        ):
            x = 100 * ex[field]
            y = 0.8 - j * 0.39
            a.plot([5, x], [y, y], lw=1, color=col)
            a.plot(x, y, "o", color=col)
            a.text(
                x - 0.12,
                y + 0.045,
                f"{name}  {x:.3f}%",
                color=col,
                ha="right",
                fontsize=8,
            )
        a.text(
            0.99,
            1.06,
            f"Rejection line    |    Width {100 * (ex['fine'] - ex['medium']):.3f} pp",
            ha="right",
            transform=a.transAxes,
            fontsize=8,
        )
        a.spines["left"].set_visible(False)
        if k:
            a.set_xlabel("Acceptance tolerance (%)")
        b = ay[k]
        mat = d.reshape(16, 6).T * 100
        b.imshow(mat, cmap="RdBu_r", norm=TwoSlopeNorm(0, -1.5, 1.5), aspect="auto")
        b.set_title(("a   ", "b   ")[k] + labels[k] + "    /    signed width (pp)")
        b.set(xticks=range(16), yticks=range(6), ylabel="Source index")
        for j, i in np.ndindex(mat.shape):
            v = mat[j, i]
            if v != 0:
                b.text(
                    i,
                    j,
                    (f"{v:+.2f}" if abs(v) >= 0.005 else ("+" if v > 0 else "−")),
                    ha="center",
                    va="center",
                    fontsize=6.45,
                    color="white" if abs(v) > 0.8 else ink,
                )
        for x in [3.5, 7.5, 11.5]:
            b.axvline(x, color="#919ba6", lw=0.65)
        if k:
            b.set_xlabel("Batch index")
        times = read(f"exp{step}_components.csv")
        assert np.all(times["grid"] == np.tile(np.arange(4), 16))
        t = times["seconds"].reshape(16, 4)
        s = summary[summary["step"] == step]
        c = az[k]
        for policy, name, color, ls in [
            ("Global", "Global band", ink, "-"),
            ("Pe", "Pe band", orange, "--"),
        ]:
            r, cost, path = budget(z, t, policy)
            rows.append([step, policy, r, cost, cost / sum(t[:, 2])])
            c.plot(
                path[:, 0] / sum(t[:, 2]),
                100 * path[:, 1],
                ls=ls,
                lw=1.8,
                label=name,
                color=color,
            )
            c.scatter(cost / sum(t[:, 2]), 0, marker="|", s=110, color=color)
            ratio = cost / sum(t[:, 2])
            c.annotate(
                f"{ratio:.3f}",
                (ratio, 0),
                (
                    0.78 if policy == "Global" else 0.55,
                    0.47 if policy == "Global" else 0.33,
                ),
                color=color,
                fontsize=8,
                arrowprops=dict(arrowstyle="-", color=color, lw=0.7),
            )
            key = "equal_cost" if policy == "Global" else "pe_cost"
            stored = flows[(flows["step"] == step) & (flows["method"] == key)]
            assert np.all(stored["flow"] == np.arange(16))
            vals = np.array(
                [
                    uncovered(q["medium"], q["fine"], w)
                    for q, w in zip(z.reshape(16, 6), stored["scale"], strict=True)
                ]
            )
            np.testing.assert_allclose(vals[:, 1] / 0.6, stored["cn"], atol=1e-12)
            np.testing.assert_allclose(
                1 - vals[:, 0] / 0.1, stored["fallback"], atol=1e-12
            )
        for method, mark, color, tag in [
            ("split", "D", blue, "Split"),
            ("band", "o", gold, "Frozen band"),
        ]:
            v = s[s["method"] == method][0]
            c.scatter(
                v["cost"] / sum(t[:, 2]),
                v["cn"] * 100,
                color=color,
                label=tag,
                marker=mark,
                s=40,
                zorder=4,
            )
        c.set_title(("a   ", "b   ")[k] + labels[k])
        c.set(ylim=(-0.06, 1.36), xlim=(0, 1.02), xlabel="Cost / uniform fine cost")
        c.grid(alpha=0.2)
    az[0].set_ylabel("Disagreement with fine grid (%)")
    az[1].legend(fontsize=7.4, loc="upper right")
    for fig_, key in [(fig, "thresholds"), (fig2, "directions"), (fig3, "budgets")]:
        save(fig_, key)
    print("exact coverage", rows)
    with (here / "coverage.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["step", "policy", "minimum_scale", "estimated_seconds", "relative_cost"]
        )
        w.writerows(rows)


if __name__ == "__main__":
    run()
