"""Gate: validate the geometric theory against an actual m-shot prototype learner on synthetic manifolds.

Outputs (results/synthetic/):
  sweeps.png            Fig. 2E-H analogue: error vs signal / bias / dimension / signal-noise overlap
  random_pairs.png      theory vs empirical error for random Gaussian manifold pairs, m in {1,2,5,10}
  finite_P.png          finite populations (P=30/60) sampled without replacement: plug-in vs unbiased
  summary.json          correlation / MAE numbers quoted in LOG.md

Run: python -m geometry.validate_synthetic
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

from geometry.prototype import prototype_error, prototype_error_gaussian
from geometry.theory import H, pair_geometry_gaussian, snr, task_theory

OUT = Path("results/synthetic")
MS = (1, 2, 5, 10)
SEED = 0
COLORS = {1: "#1f77b4", 2: "#ff7f0e", 5: "#2ca02c", 10: "#d62728"}


def basis(rng, N, k):
    return np.linalg.qr(rng.standard_normal((N, k)))[0]


def theory_err(x0a, Aa, x0b, Ab, m, variant):
    ga, gb = pair_geometry_gaussian(x0a, Aa, x0b, Ab), pair_geometry_gaussian(x0b, Ab, x0a, Aa)
    return float(H(snr(ga, m, variant))), float(H(snr(gb, m, variant)))


def sweeps(rng, n_ep=20000):
    """Paper Section M construction (Gaussian instead of ellipsoid surface): D=50, orthogonal subspaces."""
    N, D = 256, 50
    Q = basis(rng, N, 2 * D + 1)
    dhat, Ua, Ub = Q[:, 0], Q[:, 1 : D + 1], Q[:, D + 1 :]
    res = {}

    def run(name, xs, make):
        rows = []
        for x in xs:
            x0a, Aa, x0b, Ab = make(x)
            for m in MS:
                ea, _ = prototype_error_gaussian(x0a, Aa, x0b, Ab, m, n_ep, rng)
                rows.append(dict(x=float(x), m=m, emp=ea, eq1=theory_err(x0a, Aa, x0b, Ab, m, "eq1")[0],
                                 si34=theory_err(x0a, Aa, x0b, Ab, m, "si34")[0]))
        res[name] = rows

    # (E) signal: total variance R^2 per manifold, ||x0a-x0b|| = 1 => signal = 1/R^2
    run("signal", np.linspace(0.15, 1.2, 10),
        lambda s: (np.zeros(N), Ua * np.sqrt(1 / s / D), dhat, Ub * np.sqrt(1 / s / D)))
    # (F) bias: R_a^2 = 4, R_b^2 from 0 to 2 R_a^2 -> bias in (-1, 1); separation chosen so signal = 0.25
    run("bias", np.linspace(-0.95, 0.95, 10),
        lambda b: (np.zeros(N), Ua * np.sqrt(4 / D), dhat, Ub * np.sqrt(4 * (1 + b) / D)))
    # (G) dimension: R^2 = 4 spread over D' axes, signal 0.25
    def mk_dim(Dp):
        Dp = int(Dp)
        return np.zeros(N), Ua[:, :Dp] * np.sqrt(4 / Dp), dhat, Ub[:, :Dp] * np.sqrt(4 / Dp)
    run("dimension", [2, 4, 6, 10, 15, 20, 30, 40, 50], mk_dim)
    # (H) signal-noise overlap: one long axis (R_1 = 1.5) + D-1 short axes (R = 1); rotate the signal
    #     direction from orthogonal (theta = pi/2) to aligned (theta = 0) with u_1^a.
    def mk_overlap(theta):
        radii = np.ones(D)
        radii[0] = 1.5
        Aa = Ua * radii / np.sqrt(D) * 2.0
        Ab = Ub * radii / np.sqrt(D) * 2.0
        d = np.sin(theta) * dhat + np.cos(theta) * Ua[:, 0]
        return np.zeros(N), Aa, d * 1.2, Ab
    run("overlap", np.linspace(0, np.pi / 2, 9), mk_overlap)
    return res


def plot_sweeps(res):
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    labels = dict(signal="signal $\\|\\Delta x_0\\|^2$", bias="bias $R_b^2/R_a^2-1$",
                  dimension="dimension $D$", overlap="angle $\\theta$ between $\\Delta x_0$ and $u_1^a$")
    for ax, (name, rows) in zip(axes, res.items()):
        for m in MS:
            r = [x for x in rows if x["m"] == m]
            xs = [x["x"] for x in r]
            ax.plot(xs, [x["si34"] for x in r], "-", c=COLORS[m], label=f"m={m} SI.34")
            ax.plot(xs, [x["eq1"] for x in r], ":", c=COLORS[m])
            ax.plot(xs, [x["emp"] for x in r], "o", c=COLORS[m], ms=4)
        ax.set_xlabel(labels[name])
        ax.set_ylabel("error on manifold a")
    axes[0].legend(fontsize=7)
    fig.suptitle("Theory (solid: SI.34, dotted: Eq. 1) vs simulated prototype learner (dots), Gaussian manifolds")
    fig.tight_layout()
    fig.savefig(OUT / "sweeps.png", dpi=150)
    plt.close(fig)


def random_pairs(rng, n_pairs=150, n_ep=8000):
    """Random Gaussian manifold pairs: random power-law spectra, dimensions, radii, overlaps, separations."""
    N = 256
    rows = []
    for _ in range(n_pairs):
        def mk():
            K = rng.integers(5, 120)
            alpha = rng.uniform(0, 1.5)
            lam = np.arange(1, K + 1) ** (-alpha)
            lam *= rng.uniform(0.5, 2.0) / lam.sum()  # total variance R^2 in [0.5, 2]
            return basis(rng, N, K) * np.sqrt(lam)
        Aa, Ab = mk(), mk()
        d = rng.standard_normal(N)
        d /= np.linalg.norm(d)
        # mix in some of the manifolds' top axes to create signal-noise overlap
        d = d + rng.uniform(0, 1.5) * Aa[:, 0] / np.linalg.norm(Aa[:, 0]) + rng.uniform(0, 1.5) * Ab[:, 0] / np.linalg.norm(Ab[:, 0])
        d = d / np.linalg.norm(d) * rng.uniform(0.2, 1.6)
        x0a, x0b = np.zeros(N), d
        for m in MS:
            ea, eb = prototype_error_gaussian(x0a, Aa, x0b, Ab, m, n_ep, rng)
            ta1, tb1 = theory_err(x0a, Aa, x0b, Ab, m, "eq1")
            ta, tb = theory_err(x0a, Aa, x0b, Ab, m, "si34")
            rows.append(dict(m=m, emp=(ea + eb) / 2, emp_a=ea, emp_b=eb, eq1=(ta1 + tb1) / 2,
                             si34=(ta + tb) / 2, si34_a=ta, si34_b=tb))
    return rows


def finite_P(rng, n_pairs=120, n_ep=1500):
    """Finite word-like populations: P points drawn from a high-D Gaussian, prototype learner sampling
    without replacement from those P points (as in the LLM task)."""
    N = 512
    rows = []
    for _ in range(n_pairs):
        P = int(rng.choice([30, 60]))
        def mk():
            K = rng.integers(20, 200)
            lam = np.arange(1, K + 1) ** (-rng.uniform(0.3, 1.2))
            lam *= rng.uniform(0.6, 1.6) / lam.sum()
            return basis(rng, N, K) * np.sqrt(lam)
        Aa, Ab = mk(), mk()
        d = rng.standard_normal(N)
        d = d / np.linalg.norm(d) + rng.uniform(0, 1.0) * Aa[:, 0] / np.linalg.norm(Aa[:, 0])
        d = d / np.linalg.norm(d) * rng.uniform(0.3, 1.5)
        Xa = rng.standard_normal((P, Aa.shape[1])) @ Aa.T
        Xb = d + rng.standard_normal((P, Ab.shape[1])) @ Ab.T
        t = task_theory(Xa, Xb, ms=MS, variants=("eq1", "si34"))
        for m in MS:
            ea, eb = prototype_error(Xa, Xb, m, n_ep, rng)
            pop = [theory_err(np.zeros(N), Aa, d, Ab, m, "si34")]
            rows.append(dict(P=P, m=m, emp=(ea + eb) / 2, pop_si34=float(np.mean(pop[0])),
                             **{f"{e}_{v}": t["pred"][(e, v, m)]["err"] for e in ("plugin", "unbiased")
                                for v in ("eq1", "si34")}))
    return rows


def scatter_panel(ax, x, y, title):
    ax.scatter(x, y, s=8, alpha=0.6)
    ax.plot([0, 0.6], [0, 0.6], "k--", lw=1)
    r = pearsonr(x, y)[0]
    mae = np.mean(np.abs(np.asarray(x) - np.asarray(y)))
    ax.set_title(f"{title}\nr={r:.3f}  MAE={mae:.3f}", fontsize=9)
    return dict(r=float(r), mae=float(mae))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    summary = {}

    print("sweeps...")
    sw = sweeps(rng)
    plot_sweeps(sw)
    for name, rows in sw.items():
        e = np.array([r["emp"] for r in rows])
        for v in ("eq1", "si34"):
            t = np.array([r[v] for r in rows])
            summary[f"sweep_{name}_{v}_maxabs"] = float(np.max(np.abs(e - t)))

    print("random pairs...")
    rp = random_pairs(rng)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    for j, m in enumerate(MS):
        r = [x for x in rp if x["m"] == m]
        emp = [x["emp"] for x in r]
        summary[f"random_si34_m{m}"] = scatter_panel(axes[0, j], [x["si34"] for x in r], emp, f"SI.34, m={m}")
        summary[f"random_eq1_m{m}"] = scatter_panel(axes[1, j], [x["eq1"] for x in r], emp, f"Eq. 1, m={m}")
        # per-class (asymmetry) agreement
        summary[f"random_si34_m{m}_perclass_r"] = float(pearsonr(
            [x["si34_a"] for x in r] + [x["si34_b"] for x in r], [x["emp_a"] for x in r] + [x["emp_b"] for x in r])[0])
    for ax in axes[:, 0]:
        ax.set_ylabel("simulated prototype error")
    for ax in axes[1]:
        ax.set_xlabel("theory error H(SNR)")
    fig.suptitle("Random Gaussian manifold pairs (N=256): theory vs simulated prototype learner")
    fig.tight_layout()
    fig.savefig(OUT / "random_pairs.png", dpi=150)
    plt.close(fig)

    print("finite P...")
    fp = finite_P(rng)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    for j, m in enumerate(MS):
        r = [x for x in fp if x["m"] == m]
        emp = [x["emp"] for x in r]
        summary[f"finiteP_unbiased_si34_m{m}"] = scatter_panel(axes[0, j], [x["unbiased_si34"] for x in r], emp,
                                                               f"unbiased geometry + SI.34, m={m}")
        summary[f"finiteP_plugin_eq1_m{m}"] = scatter_panel(axes[1, j], [x["plugin_eq1"] for x in r], emp,
                                                            f"plug-in geometry + Eq. 1, m={m}")
        summary[f"finiteP_plugin_si34_m{m}"] = dict(
            r=float(pearsonr([x["plugin_si34"] for x in r], emp)[0]),
            mae=float(np.mean(np.abs(np.array([x["plugin_si34"] for x in r]) - emp))))
        summary[f"finiteP_population_si34_m{m}"] = dict(
            r=float(pearsonr([x["pop_si34"] for x in r], emp)[0]),
            mae=float(np.mean(np.abs(np.array([x["pop_si34"] for x in r]) - emp))),
            mean_signed=float(np.mean(np.array(emp) - np.array([x["pop_si34"] for x in r]))))
        for k in ("unbiased_si34", "plugin_eq1", "plugin_si34"):
            summary[f"finiteP_{k}_m{m}"]["mean_signed"] = float(np.mean(np.array(emp) - np.array([x[k] for x in r])))
    for ax in axes[:, 0]:
        ax.set_ylabel("simulated prototype error (finite P)")
    for ax in axes[1]:
        ax.set_xlabel("theory error")
    fig.suptitle("Finite populations (P in {30, 60}, N=512), sampling without replacement")
    fig.tight_layout()
    fig.savefig(OUT / "finite_P.png", dpi=150)
    plt.close(fig)

    json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
    for k, v in summary.items():
        print(k, v)


if __name__ == "__main__":
    main()
