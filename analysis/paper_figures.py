"""Figures for the final report, redrawn from saved tables at the final printed size.

Every figure is 5.5 in wide (the NeurIPS text width), with 7.5-8 pt text, so labels print at >= 3/4 of the
10 pt body text. Nothing here recomputes results; inputs are the CSV/parquet tables written by
analysis/analyze.py, compare_models.py, cross_prediction.py, tf_followups.py, final_analyses.py and the synthetic
sweeps (results/paper/synthetic_sweeps.json, re-simulated here if missing with the same seed as
geometry/validate_synthetic.py).

Output: report/final/figures/*.pdf
Run   : python -m analysis.paper_figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch
from scipy.stats import rankdata

from analysis.analyze import TCOL, TH, TIERS
from analysis.stats import corr, partial_corr

OUT = Path("report/final/figures")
RES = Path("results")
MODELS = ["qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b"]
SHORT = {"qwen2.5-1.5b": "1.5B", "qwen2.5-3b": "3B", "qwen2.5-7b": "7B"}
LSTAR = {"qwen2.5-1.5b": 9, "qwen2.5-3b": 14, "qwen2.5-7b": 13}
MCOL = {1: "#1f77b4", 2: "#ff7f0e", 5: "#2ca02c", 10: "#d62728"}
W = 5.5

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "lines.linewidth": 1.2, "lines.markersize": 3.5, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def merged(model):
    M = pd.read_parquet(RES / model / "tables" / "merged.parquet")
    return M[(M.rep == "ip") & (M.layer == LSTAR[model])]


def logm(ax):
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10], [1, 2, 5, 10])
    ax.minorticks_off()


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


# ----------------------------------------------------------------------------- Fig. 1 overview
def fig_overview():
    fig = plt.figure(figsize=(W, 1.95))
    # (a) prompt
    ax = fig.add_axes([0.0, 0.0, 0.25, 1])
    ax.axis("off")
    fig.text(0.005, 0.985, "(a) few-shot prompt", fontsize=8, weight="bold", va="top")
    fig.text(0.285, 0.985, "(b) LLM word representations", fontsize=8, weight="bold", va="top")
    fig.text(0.655, 0.985, "(c) three accuracies per task", fontsize=8, weight="bold", va="top")
    lines = ["Input: manatee", "Label: A", "Input: violin", "Label: B", "Input: hyena", "Label: A",
             "Input: trumpet", "Label: B", "Input: otter", "Label: ?"]
    for i, l in enumerate(lines):
        ax.text(0.06, 0.82 - i * 0.075, l, family="monospace", fontsize=7.2,
                color="#d62728" if l.endswith("?") else "k")
    ax.text(0.06, 0.02, "score: log p(A) vs log p(B)", fontsize=7, style="italic")
    # (b) geometry
    ax = fig.add_axes([0.27, 0.02, 0.36, 0.78])
    fig.text(0.285, 0.87, "★ prototype = mean of the m examples;  ◆ query", fontsize=6.6)
    rng = np.random.default_rng(3)
    A = rng.normal(size=(40, 2)) @ np.array([[0.9, 0.25], [0.0, 0.45]]) + [0, 0]
    B = rng.normal(size=(40, 2)) @ np.array([[0.55, -0.2], [0.0, 0.7]]) + [3.0, 0.9]
    ax.scatter(*A.T, s=7, c="#4c78a8", alpha=0.55, lw=0)
    ax.scatter(*B.T, s=7, c="#f58518", alpha=0.55, lw=0)
    sa, sb = A[[3, 11]], B[[5, 17]]
    ax.scatter(*sa.T, s=22, facecolor="none", edgecolor="#1f3b63", lw=1)
    ax.scatter(*sb.T, s=22, facecolor="none", edgecolor="#8a4a00", lw=1)
    pa, pb = sa.mean(0), sb.mean(0)
    ax.scatter(*pa, marker="*", s=90, c="#1f3b63", zorder=3)
    ax.scatter(*pb, marker="*", s=90, c="#8a4a00", zorder=3)
    q = np.array([1.2, 0.2])
    ax.scatter(*q, marker="D", s=20, c="#d62728", zorder=3)
    ax.plot(*np.c_[q, pa], ":", c="#d62728", lw=0.8)
    ax.plot(*np.c_[q, pb], ":", c="#d62728", lw=0.8)
    ax.add_patch(FancyArrowPatch(A.mean(0), B.mean(0), arrowstyle="<->", mutation_scale=7, lw=0.8, color="k"))
    ax.text(0.9, 1.75, "signal = distance\nbetween centroids", fontsize=6.6, ha="center")
    ax.text(-2.9, -2.3, "category A\n(mammals)", fontsize=6.8, color="#1f3b63")
    ax.text(3.9, -1.9, "category B\n(instruments)", fontsize=6.8, color="#8a4a00", ha="center")
    ax.set_xlim(-3.0, 5.0)
    ax.set_ylim(-2.4, 2.6)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    # (c) comparisons
    ax = fig.add_axes([0.66, 0.0, 0.34, 1])
    ax.axis("off")
    boxes = [(0.5, 0.70, "theory:  error = H(SNR)\nfrom signal, bias, dimension,\nsignal-noise overlap"),
             (0.5, 0.40, "prototype learner\nsimulated on the same words"),
             (0.5, 0.10, "LLM in-context accuracy\n(A/B and foo/bar labels)")]
    for x, y, t in boxes:
        ax.text(x, y, t, ha="center", va="center", fontsize=6.9,
                bbox=dict(boxstyle="round,pad=0.35", fc="#f3f3f3", ec="#888888", lw=0.6))
    ax.annotate("", (0.5, 0.52), (0.5, 0.60), arrowprops=dict(arrowstyle="<->", lw=0.7))
    ax.annotate("", (0.5, 0.21), (0.5, 0.29), arrowprops=dict(arrowstyle="<->", lw=0.7))
    ax.text(0.96, 0.56, "validation", fontsize=6.5, ha="right", style="italic")
    ax.text(0.96, 0.25, "question", fontsize=6.5, ha="right", style="italic")
    save(fig, "fig1_overview")


# ----------------------------------------------------------------------------- Fig. 2 scatter
def fig_scatter(model="qwen2.5-7b"):
    x = merged(model)
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.95), sharey=True)
    for ax, m in zip(axes, (1, 2, 5, 10)):
        s = x[x.m == m]
        for t in TIERS:
            u = s[s.tier == t]
            ax.scatter(u.theory_acc, u.llm_acc, s=6, c=TCOL[t], lw=0, alpha=0.85, label=t)
        ax.plot([0.3, 1], [0.3, 1], "k--", lw=0.6)
        nc = s[s.tier != "control"]
        ax.set_title(f"m = {m}\nr = {corr(s.theory_acc, s.llm_acc):.2f},  "
                     f"$\\rho_{{nc}}$ = {corr(nc.theory_acc, nc.llm_acc, 'spearman'):.2f}", fontsize=7.3)
        ax.set_xlim(0.35, 1.02)
        ax.set_ylim(0.35, 1.02)
        ax.set_xticks([0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("theory accuracy")
    axes[0].set_ylabel("LLM accuracy")
    axes[0].legend(loc="upper left", fontsize=6.5, handletextpad=0.1, borderaxespad=0.1, markerscale=1.5)
    fig.tight_layout(pad=0.3, w_pad=0.4)
    save(fig, "fig2_scatter_7b")


# ----------------------------------------------------------------------------- Fig. 3 difficulty predictors
PCOL = {"centroid distance": "#9e9e9e", "Mahalanobis (projected, d')": "#4c78a8",
        "Mahalanobis (full, shrinkage)": "#72b7b2", "full theory (SNR)": "#d62728"}
PLAB = {"centroid distance": "centroid distance", "Mahalanobis (projected, d')": "Mahalanobis, projected ($d'$)",
        "Mahalanobis (full, shrinkage)": "Mahalanobis, full", "full theory (SNR)": "full theory"}


def fig_difficulty():
    R = pd.read_csv(RES / "comparison" / "final_difficulty_rank.csv")
    P = pd.read_csv(RES / "comparison" / "final_quant_pooled.csv")
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.3))
    w, x0 = 0.2, np.arange(3)
    for j, field in enumerate(["rho", "rho_within_tier"]):
        ax = axes[j]
        for i, lab in enumerate(PCOL):
            g = R[R.predictor == lab].groupby("model")[field].agg(["mean", "sem"]).reindex(MODELS)
            ax.bar(x0 + (i - 1.5) * w, g["mean"], w, yerr=g["sem"], color=PCOL[lab], label=PLAB[lab],
                   error_kw=dict(lw=0.6, capsize=1.2))
        ax.set_xticks(x0, [SHORT[m] for m in MODELS])
        ax.set_ylim(0.7 if j == 0 else 0.4, 0.92 if j == 0 else 0.82)
        ax.set_ylabel("Spearman $\\rho$ with LLM accuracy" if j == 0 else "")
        ax.set_title(["(a) ranking, all tasks", "(b) ranking, within tier"][j])
    ax = axes[2]
    for i, lab in enumerate(PCOL):
        q = P[(P.predictor == lab) & P.r2_pooled_over_m.notna()].set_index("model").reindex(MODELS)
        v = q.r2_pooled_over_m if lab == "full theory (SNR)" else q.r2_pooled_with_logm_term
        ax.bar(x0 + (i - 1.5) * w, v, w, color=PCOL[lab])
    z = P[P.r2_pooled_zero_param.notna()].set_index("model").reindex(MODELS).r2_pooled_zero_param
    ax.plot(x0 + 1.5 * w, z.clip(lower=0.03), "k*", ms=7, label="full theory, no fitting")
    for xi, zi in zip(x0, z):
        if zi < 0:
            ax.annotate(f"{zi:.2f}", (xi + 1.5 * w, 0.03), xytext=(0, 5), textcoords="offset points",
                        ha="center", fontsize=6.5)
    ax.set_xticks(x0, [SHORT[m] for m in MODELS])
    ax.set_ylim(0, 1)
    ax.set_ylabel("cross-validated $R^2$")
    ax.set_title("(c) accuracy values")
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = axes[2].get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=3, fontsize=7, handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.17, 1, 1))
    save(fig, "fig3_difficulty_predictors")


# ----------------------------------------------------------------------------- Fig. 4 sample efficiency / scale
def fig_scale():
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.1))
    for ax, mo in zip(axes, MODELS):
        x = merged(mo)
        for t in ("easy", "medium", "hard", "control"):
            s = x[x.tier == t].groupby("m")
            ax.plot(s.llm_acc.mean().index, s.llm_acc.mean(), "o-", c=TCOL[t], label=t)
            if t != "control":
                ax.plot(s.theory_acc.mean().index, s.theory_acc.mean(), "--", c=TCOL[t], lw=0.9)
        logm(ax)
        ax.set_ylim(0.45, 1.0)
        ax.set_title(f"Qwen2.5-{SHORT[mo]}")
        ax.set_xlabel("examples per class $m$")
    axes[0].set_ylabel("accuracy (solid LLM,\ndashed theory)")
    for a in axes[1:3]:
        a.set_yticklabels([])
    ax = axes[3]
    for mo, c in zip(MODELS, ["#9ecae1", "#4292c6", "#08306b"]):
        s = json.load(open(RES / mo / "summary.json"))
        ms = [1, 2, 5, 10]
        ax.plot(ms, [s["m_eff"][str(m)]["m_eff"] / m for m in ms], "o-", c=c, label=SHORT[mo])
        ax.plot(ms, [s["m_eff_calibrated"][str(m)]["m_eff"] / m for m in ms], "s:", c=c, ms=2.5)
    ax.axhline(1, c="k", lw=0.5)
    logm(ax)
    ax.set_ylim(0, 1.8)
    ax.set_title("sample efficiency")
    ax.set_ylabel("$m_{\\mathrm{eff}}\\,/\\,m$")
    ax.set_xlabel("examples $m$")
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + [f"$m_{{\\mathrm{{eff}}}}$, {x}" for x in l2], loc="lower center", ncol=7, fontsize=6.6,
               handlelength=1.4, columnspacing=0.8)
    fig.tight_layout(pad=0.3, w_pad=0.5, rect=(0, 0.1, 1, 1))
    save(fig, "fig4_scale")


# ----------------------------------------------------------------------------- Fig. 5 same examples + order
def fig_how_it_learns():
    A = pd.read_csv(RES / "comparison" / "tf_same_examples.csv")
    S = pd.read_csv(RES / "comparison" / "tf_order_weighted_split.csv")
    fig, axes = plt.subplots(2, 3, figsize=(W, 3.4), sharex=True)
    for j, mo in enumerate(MODELS):
        ax = axes[0, j]
        a = A[A.model == mo].sort_values("m")
        ax.plot(a.m, a.theory, "--", c="#d62728", label="theory")
        ax.plot(a.m, a.exact_proto, "o-", c="#7f7f7f", label="prototype rule, same examples")
        ax.plot(a.m, a.llm, "s-", c="k", label="LLM")
        ax.plot(a.m, a.llm_cal, "s:", c="k", mfc="white", label="LLM, label bias removed")
        logm(ax)
        ax.set_ylim(0.5, 1.0)
        ax.set_title(f"Qwen2.5-{SHORT[mo]}")
        if j:
            ax.set_yticklabels([])
        ax = axes[1, j]
        s = S[S.model == mo]
        for ml, ls, tag in ((False, "-", "differs from"), (True, "--", "same as")):
            x = s[(s.variant == "prototype") & (s.query_matches_last == ml)].sort_values("m")
            ax.plot(x.m, x.llm_acc, ls, marker="s", c="k", label=f"LLM, answer {tag} last label")
            x = s[(s.variant == "prototype + last label") & (s.query_matches_last == ml)].sort_values("m")
            ax.plot(x.m, x.pred_acc, ls, marker="o", c="#1f77b4", label=f"prototype + last-label term, {tag}")
        ax.axhline(0.5, c="k", lw=0.4)
        logm(ax)
        ax.set_ylim(0.25, 1.0)
        ax.set_xlabel("examples per class $m$")
        if j:
            ax.set_yticklabels([])
    axes[0, 0].set_ylabel("mean accuracy\n(non-control tasks)")
    axes[1, 0].set_ylabel("accuracy, split by\nlast example's label")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=6.8, handlelength=2.0, columnspacing=1.0)
    h, l = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=6.8, handlelength=2.0, columnspacing=1.2)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4, rect=(0, 0.1, 1, 0.94))
    save(fig, "fig5_how_it_learns")


# ----------------------------------------------------------------------------- Fig. 6 learning rules
def fig_rules():
    L = pd.read_csv(RES / "comparison" / "final_learning_rules.csv")
    cols = {"prototype": "#7f7f7f", "exemplar (GCM)": "#2ca02c", "whitened prototype": "#9467bd"}
    labs = {"prototype": "prototype rule", "exemplar (GCM)": "exemplar rule (GCM)",
            "whitened prototype": "whitened prototype rule"}
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.95), sharey=True)
    for ax, mo in zip(axes, MODELS):
        s = L[(L.model == mo) & L.last_label]
        for r, c in cols.items():
            x = s[s.rule == r].sort_values("m")
            ax.plot(x.m, x.kappa, "o-", c=c, label=labs[r])
        x = s[s.rule == "prototype"].sort_values("m")
        ax.plot(x.m, x.kappa_self_AB_vs_foobar, ":", c="k", lw=1.3, label="LLM vs itself (A/B vs foo/bar)")
        ax.axhline(0, c="k", lw=0.4)
        logm(ax)
        ax.set_title(f"Qwen2.5-{SHORT[mo]}")
        ax.set_xlabel("examples per class $m$")
    axes[0].set_ylabel("error consistency $\\kappa$\nwith the LLM")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.8, handlelength=1.6, columnspacing=1.0)
    fig.tight_layout(pad=0.3, w_pad=0.4, rect=(0, 0.11, 1, 1))
    save(fig, "fig6_learning_rules")


# ----------------------------------------------------------------------------- appendix figures
def fig_sweeps():
    res = json.load(open(RES / "paper" / "synthetic_sweeps.json"))
    labels = dict(signal="signal $\\|\\Delta x_0\\|^2$", bias="bias $R_b^2/R_a^2-1$", dimension="dimension $D$",
                  overlap="angle between $\\Delta x_0$ and $u_1^a$")
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.75))
    for ax, (name, rows) in zip(axes, res.items()):
        for m in (1, 2, 5, 10):
            r = [x for x in rows if x["m"] == m]
            xs = [x["x"] for x in r]
            ax.plot(xs, [x["si34"] for x in r], "-", c=MCOL[m], lw=1, label=f"m={m}")
            ax.plot(xs, [x["eq1"] for x in r], ":", c=MCOL[m], lw=0.9)
            ax.plot(xs, [x["emp"] for x in r], "o", c=MCOL[m], ms=2.2)
        ax.set_xlabel(labels[name])
    axes[0].set_ylabel("error on manifold $a$")
    axes[0].legend(fontsize=6.3, handlelength=1, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.4)
    save(fig, "figA1_sweeps")


def fig_theory_vs_sim(model="qwen2.5-7b"):
    x = merged(model)
    fig, axes = plt.subplots(1, 4, figsize=(W, 1.75), sharey=True)
    for ax, m in zip(axes, (1, 2, 5, 10)):
        s = x[x.m == m]
        ax.scatter(s[f"{TH}_err"], s.sim_err, s=5, c=[TCOL[t] for t in s.tier], lw=0, label="SI.34, unbiased")
        ax.scatter(s.th_plugin_eq1_err, s.sim_err, s=5, marker="x", lw=0.4, c="#555555", alpha=0.5,
                   label="Eq. 1, plug-in")
        ax.plot([0, 0.55], [0, 0.55], "k--", lw=0.6)
        ax.set_title(f"m = {m}: r = {corr(s[f'{TH}_err'], s.sim_err):.3f}", fontsize=7.3)
        ax.set_xlabel("theory error")
    axes[0].set_ylabel("simulated error")
    axes[0].legend(fontsize=6.3, loc="upper left", handletextpad=0.1, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.4)
    save(fig, "figA2_theory_vs_sim_7b")


def fig_layers():
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.85), sharey=True)
    for ax, mo in zip(axes, MODELS):
        C = pd.read_csv(RES / mo / "tables" / "correlations.csv")
        c = C[(C.rep == "ip") & (C.method == "spearman") & (C.subset == "noncontrol")]
        for m in (1, 2, 5, 10):
            s = c[(c.predictor == "theory (SI.34, unbiased)") & (c.m == m)].sort_values("layer")
            ax.plot(s.layer, s.r, c=MCOL[m], label=f"m={m}")
        s = c[(c.predictor == "linear probe acc") & (c.m == 5)].sort_values("layer")
        ax.plot(s.layer, s.r, ":", c="k", lw=0.9, label="linear probe, m=5")
        ax.axvline(LSTAR[mo], c="k", lw=0.6, alpha=0.5)
        ax.set_title(f"Qwen2.5-{SHORT[mo]}")
        ax.set_xlabel("layer")
    axes[0].set_ylabel("Spearman $\\rho$, theory vs LLM\n(non-control tasks)")
    axes[0].legend(fontsize=6.3, loc="lower right", handlelength=1.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.4)
    save(fig, "figA3_layers")


def fig_terms(model="qwen2.5-7b", m=5):
    x = merged(model)
    x = x[x.m == m].copy()
    x["geo_csa"] = 0.5 * (x.unbiased_a_sn_a / x.unbiased_a_signal.clip(lower=1e-6)
                          + x.unbiased_b_sn_a / x.unbiased_b_signal.clip(lower=1e-6))
    terms = [("geo_signal", "signal"), ("geo_absbias", "|bias|"), ("geo_Da", "dimension $D$"),
             ("geo_csa", "signal-noise\noverlap / signal"), (f"{TH}_snr", "full SNR")]
    nc = x[x.tier != "control"]
    fig, axes = plt.subplots(1, 5, figsize=(W, 1.95), sharey=True)
    for ax, (col, lab) in zip(axes, terms):
        for t in TIERS:
            u = x[x.tier == t]
            ax.scatter(u[col], u.llm_acc, s=4, c=TCOL[t], lw=0)
        rn = corr(nc[col], nc.llm_acc, "spearman")
        pr = partial_corr(rankdata(nc[col]), rankdata(nc.llm_acc), rankdata(nc.geo_signal)[:, None]) \
            if col != "geo_signal" else np.nan
        ax.set_title(f"$\\rho$ = {rn:.2f}" + ("" if np.isnan(pr) else f"\npartial = {pr:.2f}"), fontsize=7)
        ax.set_xlabel(lab, fontsize=7.3)
        if col == "geo_csa":
            ax.set_xlim(0, np.nanpercentile(x[col], 98) * 1.1)
        ax.tick_params(labelsize=6.5)
    axes[0].set_ylabel(f"LLM accuracy (m={m})")
    fig.tight_layout(pad=0.3, w_pad=0.3)
    save(fig, "figA4_terms_7b")


def fig_failures(model="qwen2.5-7b"):
    F = pd.read_csv(RES / model / "tables" / "residuals.csv")
    Fa = F.groupby(["task_id", "name", "tier", "kind"]).resid.mean().sort_values()
    show = pd.concat([Fa.head(10), Fa.tail(10)])
    fig, ax = plt.subplots(figsize=(W, 2.9))
    ax.barh(range(len(show)), show.values, color=[TCOL[t] for t in show.index.get_level_values("tier")])
    ax.set_yticks(range(len(show)), [f"{n}  [{k}]" for n, k in zip(show.index.get_level_values("name"),
                                                                 show.index.get_level_values("kind"))], fontsize=6.6)
    ax.axvline(0, c="k", lw=0.5)
    ax.set_xlabel("residual: LLM accuracy $-$ theory at fitted $m_{\\mathrm{eff}}$")
    fig.tight_layout(pad=0.3)
    save(fig, "figA5_failures_7b")


def fig_cross():
    X = pd.read_csv(RES / "comparison" / "cross_prediction.csv")
    X = X[~X.source.str.contains("normalised")]
    g = X.groupby(["source", "target"])[["rho_noncontrol", "rho_within_tier"]].mean().reset_index()
    src = ["qwen2.5-1.5b ip L9", "qwen2.5-3b ip L14", "qwen2.5-7b ip L13", "MiniLM-L6 (external) cf"]
    names = ["Qwen 1.5B", "Qwen 3B", "Qwen 7B", "MiniLM"]
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.85))
    for ax, field, title in zip(axes, ["rho_noncontrol", "rho_within_tier"], ["non-control tasks", "within tier"]):
        P = g.pivot(index="source", columns="target", values=field).reindex(src)[MODELS]
        im = ax.imshow(P.values, cmap="Blues", vmin=0.3, vmax=0.95, aspect="auto")
        for a in range(P.shape[0]):
            for b in range(P.shape[1]):
                v = P.values[a, b]
                ax.text(b, a, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.75 else "k")
        ax.set_xticks(range(3), [f"{SHORT[m]} behavior" for m in MODELS])
        ax.set_yticks(range(4), names if field == "rho_noncontrol" else [])
        if field == "rho_noncontrol":
            ax.set_ylabel("geometry from")
        ax.set_title(f"({'a' if field == 'rho_noncontrol' else 'b'}) {title}")
        for s in ("left", "bottom"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    save(fig, "figA6_cross_prediction")


def fig_order_variants():
    O = pd.read_csv(RES / "comparison" / "tf_order_weighted.csv")
    cols = {"prototype": "#7f7f7f", "order-weighted prototype": "#ff7f0e", "prototype + last label": "#1f77b4",
            "order-weighted + last label": "#d62728"}
    fig, axes = plt.subplots(1, 3, figsize=(W, 1.9), sharey=True)
    for ax, mo in zip(axes, MODELS):
        o = O[O.model == mo]
        for v, c in cols.items():
            x = o[o.variant == v].sort_values("m")
            if v.startswith("order-weighted"):
                base = "prototype" if v == "order-weighted prototype" else "prototype + last label"
                x = pd.concat([o[(o.variant == base) & (o.m == 1)], x])
            ax.plot(x.m, x.agreement, "o-", c=c, label=v)
        logm(ax)
        ax.set_title(f"Qwen2.5-{SHORT[mo]}")
        ax.set_xlabel("examples per class $m$")
    axes[0].set_ylabel("held-out agreement\nwith LLM choice")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=6.8, handlelength=1.4, columnspacing=0.9)
    fig.tight_layout(pad=0.3, w_pad=0.4, rect=(0, 0.1, 1, 1))
    save(fig, "figA7_order_variants")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_overview()
    fig_scatter()
    fig_difficulty()
    fig_scale()
    fig_how_it_learns()
    fig_rules()
    sw = RES / "paper" / "synthetic_sweeps.json"
    if not sw.exists():  # same seed and call order as geometry/validate_synthetic.py -> identical numbers
        from geometry.validate_synthetic import SEED, sweeps
        sw.parent.mkdir(parents=True, exist_ok=True)
        json.dump(sweeps(np.random.default_rng(SEED)), open(sw, "w"))
    fig_sweeps()
    fig_theory_vs_sim()
    fig_layers()
    fig_terms()
    fig_failures()
    fig_cross()
    fig_order_variants()


if __name__ == "__main__":
    main()
