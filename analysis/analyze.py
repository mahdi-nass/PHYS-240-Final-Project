"""Three-way comparison (theory vs simulated prototype learner vs LLM), baselines, controls, figures.

Inputs : results/<tag>/geometry.parquet, results/<tag>/behavior/trials_m*.parquet, data/concepts.csv
Outputs: results/<tag>/tables/*.csv, results/<tag>/figures/*.png, results/<tag>/summary.json
Run    : python -m analysis.analyze --config config/qwen2.5-1.5b.yaml

Primary choices (fixed a priori, see LOG.md):
  representation = in-prompt word means ('ip'); theory = SI.34 with unbiased geometry ('th_unbiased_si34');
  LLM metric = raw accuracy with A/B labels; layer L* = layer maximising mean simulated-prototype accuracy
  (uses no behavioral data). Post-hoc best layers are reported separately and flagged.
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.stats import boot_corr, boot_corr_diff, corr, partial_corr, within_group_corr
from extraction.model_utils import load_config, load_tasks, out_dir

TIERS = ["easy", "medium", "hard", "control"]
TCOL = {"easy": "#2b8cbe", "medium": "#31a354", "hard": "#e6550d", "control": "#969696"}
MCOL = {1: "#1f77b4", 2: "#ff7f0e", 5: "#2ca02c", 10: "#d62728"}
TH = "th_unbiased_si34"
PRED = {  # predictor name -> (column, sign) ; all oriented so that larger = predicts higher accuracy
    "theory (SI.34, unbiased)": ("theory_acc", 1),
    "theory (Eq.1, plug-in)": ("eq1_acc", 1),
    "simulated prototype": ("sim_acc", 1),
    "centroid cosine dist (raw)": ("cos_dist_raw", 1),
    "centroid cosine dist (centred)": ("cos_dist_centered", 1),
    "normalised centroid dist": ("norm_dist", 1),
    "linear probe acc": ("probe_acc", 1),
}


# ----------------------------------------------------------------------------------------- data
def load_trials(rdir):
    ms = sorted(int(p.stem.split("_m")[1]) for p in (rdir / "behavior").glob("trials_m*.parquet"))
    return pd.concat([pd.read_parquet(rdir / "behavior" / f"trials_m{m}.parquet") for m in ms], ignore_index=True)


def llm_tables(tr: pd.DataFrame):
    """Per (labelset, task, m): raw acc, per-class acc, calibrated acc; per (labelset, task, m, layer): icp acc."""
    tr = tr.copy()
    margin = tr.logp_correct - tr.logp_incorrect
    # s = logit for the class-a label: + margin if query in a, - margin if query in b
    s = np.where(tr.query_class == "a", margin, -margin)
    grp = ["labelset", "task_id", "m", "set_idx", "swap"]
    tr["s"] = s
    # prompt-level label-bias calibration: subtract the mean over the (balanced) queries sharing a prefix
    tr["s_cal"] = tr.s - tr.groupby(grp).s.transform("mean")
    tr["correct_cal"] = np.where(tr.query_class == "a", tr.s_cal > 0, tr.s_cal < 0).astype(float)
    g = tr.groupby(["labelset", "task_id", "tier", "m"])
    llm = g.agg(llm_acc=("correct", "mean"), llm_acc_cal=("correct_cal", "mean"), n=("correct", "size"),
                llm_margin=("logp_correct", "mean"), pmass=("pmass", "mean")).reset_index()
    llm["llm_margin"] = g.apply(lambda x: (x.logp_correct - x.logp_incorrect).mean()).values
    pc = tr.groupby(["labelset", "task_id", "m", "query_class"]).correct.mean().unstack("query_class")
    llm = llm.join(pc.rename(columns={"a": "llm_acc_a", "b": "llm_acc_b"}), on=["labelset", "task_id", "m"])
    # in-context prototype learner (actual in-prompt states of each trial)
    pm = np.stack(tr.proto_margin.values)  # n x nL
    corr_ = (pm > 0) + 0.5 * (pm == 0)
    keys = tr[["labelset", "task_id", "m"]].copy()
    icp = pd.DataFrame(corr_, columns=range(pm.shape[1]))
    icp = pd.concat([keys.reset_index(drop=True), icp], axis=1).groupby(["labelset", "task_id", "m"]).mean()
    icp = icp.stack().rename("icp_acc").reset_index().rename(columns={"level_3": "layer_idx"})
    return llm, icp


def task_covariates(tasks, concepts, tok_counts=None):
    z = concepts.set_index("word").zipf
    rows = []
    for t in tasks:
        za, zb = z.loc[t["words_a"]], z.loc[t["words_b"]]
        r = dict(task_id=t["id"], kind=t["kind"], name=f"{t['a']} vs {t['b']}", zipf_mean=float(np.r_[za, zb].mean()),
                 zipf_absdiff=float(abs(za.mean() - zb.mean())))
        if tok_counts is not None:
            r["multitoken_frac"] = float(np.mean([tok_counts[w] > 1 for w in t["words_a"] + t["words_b"]]))
        rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------- analysis
def build_merged(geo, llm, icp, layers, cov, labelset="AB"):
    g = geo.copy()
    g["theory_acc"] = 1 - g[f"{TH}_err"]
    g["eq1_acc"] = 1 - g["th_plugin_eq1_err"]
    g["sim_acc"] = 1 - g.sim_err
    l = llm[llm.labelset == labelset].drop(columns=["labelset", "tier"])
    g = g.merge(l, on=["task_id", "m"], how="inner")
    ic = icp[icp.labelset == labelset].copy()
    ic["layer"] = ic.layer_idx.map(dict(enumerate(layers)))
    g = g.merge(ic[["task_id", "m", "layer", "icp_acc"]], on=["task_id", "m", "layer"], how="left")
    g = g.merge(cov.drop(columns=["kind"]), on="task_id", how="left")
    # symmetrised geometry for plotting (mean over the two directions)
    for k in ("signal", "Da", "sn_a"):
        g[f"geo_{k}"] = 0.5 * (g[f"unbiased_a_{k}"] + g[f"unbiased_b_{k}"])
    g["geo_absbias"] = 0.5 * (g.unbiased_a_bias.abs() + g.unbiased_b_bias.abs())
    return g


def corr_table(M, n_boot=1000):
    rows = []
    for (rep, layer, m), x in M.groupby(["rep", "layer", "m"]):
        for subset, s in (("all", x), ("noncontrol", x[x.tier != "control"])):
            y = s.llm_acc.values
            for name, (col, sign) in PRED.items():
                v = sign * s[col].values
                for meth in ("pearson", "spearman"):
                    r, lo, hi = boot_corr(v, y, meth, n_boot)
                    rows.append(dict(rep=rep, layer=layer, m=m, subset=subset, predictor=name, method=meth, r=r,
                                     lo=lo, hi=hi, within_tier=within_group_corr(v, y, s.tier, meth)))
            if rep == "ip":
                for meth in ("pearson", "spearman"):
                    r, lo, hi = boot_corr(s.icp_acc.values, y, meth, n_boot)
                    rows.append(dict(rep=rep, layer=layer, m=m, subset=subset, predictor="in-context prototype",
                                     method=meth, r=r, lo=lo, hi=hi,
                                     within_tier=within_group_corr(s.icp_acc.values, y, s.tier, meth)))
            for meth in ("pearson", "spearman"):  # validation: theory vs simulation
                r, lo, hi = boot_corr(s.theory_acc.values, s.sim_acc.values, meth, n_boot)
                rows.append(dict(rep=rep, layer=layer, m=m, subset=subset, predictor="theory vs sim (validation)",
                                 method=meth, r=r, lo=lo, hi=hi,
                                 within_tier=within_group_corr(s.theory_acc.values, s.sim_acc.values, s.tier, meth)))
    return pd.DataFrame(rows)


def pick_layers(M, C):
    """A-priori layer (max mean simulated accuracy; no behavior) and post-hoc best layer per rep."""
    out = {}
    for rep, x in M.groupby("rep"):
        sim = x.groupby("layer").sim_acc.mean()
        c = C[(C.rep == rep) & (C.predictor == "theory (SI.34, unbiased)") & (C.method == "pearson") & (C.subset == "all")]
        cm = c.groupby("layer").r.mean()
        out[rep] = dict(apriori=int(sim.idxmax()), posthoc=int(cm.idxmax()),
                        apriori_r=float(cm.loc[sim.idxmax()]), posthoc_r=float(cm.max()))
    return out


def split_half_layer_cv(M, rep="ip", n_rep=200, seed=0):
    """Choose the best layer on half the tasks, evaluate r(theory, LLM) on the other half (mean over m)."""
    rng = np.random.default_rng(seed)
    x = M[M.rep == rep]
    tasks = x.task_id.unique()
    vals = []
    for _ in range(n_rep):
        perm = rng.permutation(tasks)
        A, B = set(perm[: len(perm) // 2]), set(perm[len(perm) // 2:])
        sa = x[x.task_id.isin(A)].groupby(["layer", "m"]).apply(lambda d: corr(d.theory_acc, d.llm_acc)).groupby("layer").mean()
        L = sa.idxmax()
        sb = x[x.task_id.isin(B) & (x.layer == L)].groupby("m").apply(lambda d: corr(d.theory_acc, d.llm_acc)).mean()
        vals.append(sb)
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _kappa(a, b):
    """Error consistency (Geirhos et al. 2020): Cohen's kappa on correct/incorrect trial outcomes."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pa, pb = a.mean(), b.mean()
    c_exp = pa * pb + (1 - pa) * (1 - pb)
    c_obs = np.mean(a == b)
    return np.nan if c_exp >= 1 - 1e-9 else (c_obs - c_exp) / (1 - c_exp)


def error_consistency(tr, layers):
    """Trial-level agreement between the LLM and the in-context prototype rule at every layer, per (task, m),
    plus the LLM's self-consistency across label sets (A/B vs foo/bar on identical draws) as a ceiling."""
    key = ["task_id", "m", "set_idx", "swap", "query", "query_class"]
    ab = tr[tr.labelset == "AB"].set_index(key)
    fb = tr[tr.labelset == "foobar"].set_index(key)
    rows = []
    for (task, m), s in ab.groupby(level=["task_id", "m"]):
        tier = s.tier.iloc[0]
        llm = (s.correct.values > 0.5).astype(float)
        pm = np.stack(s.proto_margin.values)
        r = dict(task_id=task, m=m, tier=tier)
        f = fb.reindex(s.index)
        if f.correct.notna().all():
            r["kappa_llm_AB_vs_foobar"] = _kappa(llm, (f.correct.values > 0.5).astype(float))
            r["kappa_llmcal_AB_vs_foobar"] = _kappa(s.correct_cal.values, f.correct_cal.values)
        # margin correlation: LLM logit margin vs prototype margin (z-scored per layer)
        lm = (s.logp_correct - s.logp_incorrect).values
        llm_cal = s.correct_cal.values
        for k, L in enumerate(layers):
            r[f"kappa_L{L}"] = _kappa(llm, (pm[:, k] > 0).astype(float))
            r[f"kappacal_L{L}"] = _kappa(llm_cal, (pm[:, k] > 0).astype(float))
            r[f"rmargin_L{L}"] = corr(lm, pm[:, k], "spearman")
        rows.append(r)
    return pd.DataFrame(rows)


def item_level(tr, tasks, cdir, L, ms):
    """Within-task item analysis: does a query word's geometric typicality predict how often the LLM classifies it
    correctly? Typicality = leave-one-out prototype margin (||x - c_other||^2 - ||x - c_own,-x||^2) / mean R^2,
    computed from full-category centroids of the given representation (word-mean manifolds)."""
    from analysis.compute_geometry import load_rep

    acc = tr[tr.labelset == "AB"].groupby(["task_id", "m", "query"]).correct.mean()
    accf = tr[tr.labelset == "foobar"].groupby(["task_id", "m", "query"]).correct.mean()
    rows = []
    for rep in ("cf", "ip"):
        for m in ms:
            vec = load_rep(cdir, rep, m if rep == "ip" else None, L)
            for t in tasks:
                if t["tier"] == "control":
                    continue
                wa = [w for w in t["words_a"] if w in vec]
                wb = [w for w in t["words_b"] if w in vec]
                Xa, Xb = np.stack([vec[w] for w in wa]), np.stack([vec[w] for w in wb])
                ca, cb = Xa.mean(0), Xb.mean(0)
                R2 = 0.5 * (((Xa - ca) ** 2).sum(1).mean() + ((Xb - cb) ** 2).sum(1).mean())
                marg = {}
                for X, words, c_own, c_oth in ((Xa, wa, ca, cb), (Xb, wb, cb, ca)):
                    n = len(X)
                    loo = (c_own * n - X) / (n - 1)  # centroid without the item itself
                    marg.update(dict(zip(words, (((X - c_oth) ** 2).sum(1) - ((X - loo) ** 2).sum(1)) / R2)))
                try:
                    a = acc.loc[(t["id"], m)]
                except KeyError:
                    continue
                common = [w for w in a.index if w in marg]
                ceil = np.nan
                if (t["id"], m) in accf.index.droplevel(2):
                    f = accf.loc[(t["id"], m)].reindex(common)
                    ceil = corr(a.loc[common].values, f.values, "spearman")
                rows.append(dict(rep=rep, m=m, task_id=t["id"], tier=t["tier"], n_items=len(common),
                                 rho=corr([marg[w] for w in common], a.loc[common].values, "spearman"),
                                 rho_llm_AB_vs_foobar=ceil))
    return pd.DataFrame(rows)


def static_trial_prototype(tr, tasks, cfg, L):
    """Trial-matched prototype decisions computed from position-independent word vectors (context-free, and
    in-prompt word means) of exactly the support and query words of each prompt. Avoids the recency
    contamination of the per-trial in-prompt states. Returns per-trial columns + kappa summary."""
    from analysis.compute_geometry import load_rep
    from behavior.prompts import draw_support_sets

    b = cfg["behavior"]
    tmap = {t["id"]: t for t in tasks}
    cdir = out_dir(cfg, "cache")
    d = tr[tr.labelset == "AB"].copy()
    out = {}
    for rep in ("cf", "ip"):
        dec = np.full(len(d), np.nan)
        for m in sorted(d.m.unique()):
            vec = load_rep(cdir, rep, int(m) if rep == "ip" else None, L)
            sel = np.where(d.m.values == m)[0]
            sub = d.iloc[sel]
            protos = {}
            for tid in sub.task_id.unique():
                for s in draw_support_sets(tmap[tid], int(m), b["n_support_sets"], b["queries_per_class"], cfg["seed"]):
                    va = [vec[w] for w, c in s.support if c == "a" and w in vec]
                    vb = [vec[w] for w, c in s.support if c == "b" and w in vec]
                    if va and vb:
                        protos[(tid, s.set_idx)] = (np.mean(va, 0), np.mean(vb, 0))
            for i, (tid, si, q, qc) in zip(sel, zip(sub.task_id, sub.set_idx, sub["query"], sub.query_class)):
                p = protos.get((tid, si))
                if p is None or q not in vec:
                    continue
                da, db = ((vec[q] - p[0]) ** 2).sum(), ((vec[q] - p[1]) ** 2).sum()
                dec[i] = float((da < db) if qc == "a" else (db < da))
        out[rep] = dec
    rows = []
    for (tid, m), idx in d.groupby(["task_id", "m"]).indices.items():
        s = d.iloc[idx]
        if s.tier.iloc[0] == "control":
            continue
        r = dict(task_id=tid, m=m)
        for rep in out:
            v = out[rep][idx]
            ok = np.isfinite(v)
            r[f"acc_{rep}"] = float(np.nanmean(v))
            r[f"kappa_{rep}"] = _kappa((s.correct.values[ok] > 0.5).astype(float), v[ok])
            r[f"kappacal_{rep}"] = _kappa(s.correct_cal.values[ok], v[ok])
        rows.append(r)
    return pd.DataFrame(rows)


def order_effects(tr, tasks, cfg, layers, LA):
    """Accuracy of the LLM and of the in-context prototype rule split by whether the query's class equals the
    class of the LAST support example (positional heuristics: recency vs alternation)."""
    from behavior.prompts import draw_support_sets

    b = cfg["behavior"]
    tmap = {t["id"]: t for t in tasks}
    k = layers.index(LA)
    d = tr[(tr.labelset == "AB") & (tr.tier != "control")].copy()
    last = {}
    for m in d.m.unique():
        for tid in d.task_id.unique():
            for s in draw_support_sets(tmap[tid], int(m), b["n_support_sets"], b["queries_per_class"], cfg["seed"]):
                last[(tid, int(m), s.set_idx)] = s.support[-1][1]
    d["query_matches_last"] = [last[(t, int(m), s)] == c for t, m, s, c in zip(d.task_id, d.m, d.set_idx, d.query_class)]
    d["icp_correct"] = [float(pm[k] > 0) for pm in d.proto_margin]
    mg = d.logp_correct - d.logp_incorrect
    d["s"] = np.where(d.query_class == "a", mg, -mg)
    d["s"] -= d.groupby(["task_id", "m", "set_idx", "swap"]).s.transform("mean")
    d["correct_cal"] = np.where(d.query_class == "a", d.s > 0, d.s < 0).astype(float)
    g = d.groupby(["m", "query_matches_last"]).agg(llm_acc=("correct", "mean"), llm_acc_cal=("correct_cal", "mean"),
                                                   icp_acc=("icp_correct", "mean"), n=("correct", "size"))
    return g.reset_index()


# ----------------------------------------------------------------------------------------- figures
def fig_corr_vs_layer(C, layers_sel, path, subset="all", field="r", title_extra=""):
    reps = [r for r in ("cf", "ip") if r in C.rep.unique()]
    ms = sorted(C.m.unique())
    fig, axes = plt.subplots(len(reps), len(ms), figsize=(4.2 * len(ms), 3.6 * len(reps)), squeeze=False, sharey=True)
    show = [("theory (SI.34, unbiased)", "k", "-"), ("simulated prototype", "#d62728", "--"),
            ("in-context prototype", "#9467bd", "-."), ("linear probe acc", "#2ca02c", ":"),
            ("centroid cosine dist (centred)", "#1f77b4", ":"), ("normalised centroid dist", "#ff7f0e", ":"),
            ("theory vs sim (validation)", "#7f7f7f", "-")]
    for i, rep in enumerate(reps):
        for j, m in enumerate(ms):
            ax = axes[i, j]
            c = C[(C.rep == rep) & (C.m == m) & (C.method == "pearson") & (C.subset == subset)]
            for name, col, ls in show:
                s = c[c.predictor == name].sort_values("layer")
                if s.empty:
                    continue
                lw = 2.2 if name.startswith("theory (") else 1.3
                ax.plot(s.layer, s[field], ls, c=col, lw=lw, label=name)
                if name.startswith("theory (") and field == "r":
                    ax.fill_between(s.layer, s.lo, s.hi, color=col, alpha=0.12)
            ax.axvline(layers_sel[rep]["apriori"], c="k", lw=0.8, alpha=0.4)
            ax.axhline(0, c="k", lw=0.5)
            ax.set_title(f"{'context-free' if rep == 'cf' else 'in-prompt'}, m={m}", fontsize=10)
            if j == 0:
                ax.set_ylabel(("Pearson r with LLM accuracy" if field == "r" else "within-tier r") + "\n(across tasks)")
            if i == len(reps) - 1:
                ax.set_xlabel("layer")
    axes[0, -1].legend(fontsize=7, loc="lower right")
    fig.suptitle(f"Correlation with LLM in-context accuracy vs layer ({subset} tasks){title_extra}; "
                 f"vertical line = a-priori layer", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_scatter(M, rep, L, path, xcol="theory_acc", xlabel="theory-predicted accuracy"):
    x = M[(M.rep == rep) & (M.layer == L)]
    ms = sorted(x.m.unique())
    fig, axes = plt.subplots(1, len(ms), figsize=(4.2 * len(ms), 4.2), squeeze=False)
    for ax, m in zip(axes[0], ms):
        s = x[x.m == m]
        for tier in TIERS:
            t = s[s.tier == tier]
            ax.scatter(t[xcol], t.llm_acc, s=18, c=TCOL[tier], label=tier, alpha=0.8, edgecolor="none")
        ax.plot([0.3, 1], [0.3, 1], "k--", lw=0.8)
        r, lo, hi = boot_corr(s[xcol], s.llm_acc)
        rs = corr(s[xcol], s.llm_acc, "spearman")
        ax.set_title(f"m={m}: r={r:.2f} [{lo:.2f},{hi:.2f}], ρ={rs:.2f}", fontsize=9)
        ax.set_xlabel(xlabel)
        ax.set_xlim(0.3, 1.02)
        ax.set_ylim(0.3, 1.02)
    axes[0, 0].set_ylabel("LLM accuracy (A/B labels)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{'in-prompt' if rep == 'ip' else 'context-free'} representations, layer {L}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_acc_vs_m(M, llm, rep, L, path):
    x = M[(M.rep == rep) & (M.layer == L)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    for ax, tier in zip(axes, TIERS):
        s = x[x.tier == tier].groupby("m")
        ax.plot(s.llm_acc.mean().index, s.llm_acc.mean(), "o-", c="k", lw=2, label="LLM (A/B)")
        lf = llm[(llm.labelset == "foobar") & (llm.tier == tier)].groupby("m").llm_acc.mean()
        if len(lf):
            ax.plot(lf.index, lf, "o-", c="#7f7f7f", lw=1.2, label="LLM (foo/bar)")
        ax.plot(s.theory_acc.mean().index, s.theory_acc.mean(), "s--", c="#d62728", label="theory (SI.34)")
        ax.plot(s.sim_acc.mean().index, s.sim_acc.mean(), "^:", c="#ff7f0e", label="simulated prototype")
        ax.plot(s.icp_acc.mean().index, s.icp_acc.mean(), "d-.", c="#9467bd", label="in-context prototype")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10])
        ax.set_xticklabels([1, 2, 5, 10])
        ax.set_title(f"{tier} (n={x[x.tier == tier].task_id.nunique()})")
        ax.set_xlabel("shots per class m")
        ax.axhline(0.5, c="k", lw=0.5)
    axes[0].set_ylabel("accuracy (mean over tasks)")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Accuracy vs number of shots ({'in-prompt' if rep == 'ip' else 'context-free'}, layer {L})")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_geometry_terms(M, rep, L, m, path):
    """Each geometric quantity vs LLM accuracy; titles give Spearman rho and the partial rho controlling for the
    signal term (rank-based), since overlaps scale with the signal by construction."""
    from scipy.stats import rankdata

    x = M[(M.rep == rep) & (M.layer == L) & (M.m == m)].copy()
    x["geo_csa"] = 0.5 * (x.unbiased_a_sn_a / x.unbiased_a_signal.clip(lower=1e-6)
                          + x.unbiased_b_sn_a / x.unbiased_b_signal.clip(lower=1e-6))
    terms = [("geo_signal", "signal $\\|\\Delta x_0\\|^2$"), ("geo_absbias", "|bias| $|R_b^2/R_a^2-1|$"),
             ("geo_Da", "dimension $D$ (participation ratio)"),
             ("geo_csa", "signal-noise overlap / signal\n$\\|\\Delta x_0 U_a\\|^2/\\|\\Delta x_0\\|^2$"),
             (f"{TH}_snr", "SNR (SI.34)")]
    nc = x[x.tier != "control"]
    fig, axes = plt.subplots(1, len(terms), figsize=(4 * len(terms), 3.9), sharey=True)
    out = {}
    for ax, (col, lab) in zip(axes, terms):
        for tier in TIERS:
            t = x[x.tier == tier]
            ax.scatter(t[col], t.llm_acc, s=16, c=TCOL[tier], label=tier, alpha=0.8, edgecolor="none")
        rn = corr(nc[col], nc.llm_acc, "spearman")
        pr = partial_corr(rankdata(nc[col]), rankdata(nc.llm_acc), rankdata(nc.geo_signal)[:, None]) \
            if col != "geo_signal" else np.nan
        out[col] = dict(rho_noncontrol=rn, partial_rho_given_signal=pr)
        ax.set_title(f"non-control ρ={rn:.2f}" + ("" if np.isnan(pr) else f"; partial|signal={pr:.2f}"), fontsize=9)
        ax.set_xlabel(lab)
        if col == "geo_csa":
            ax.set_xlim(0, np.nanpercentile(x[col], 98) * 1.1)
    axes[0].set_ylabel(f"LLM accuracy (m={m})")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Geometric quantities vs LLM accuracy ({'in-prompt' if rep == 'ip' else 'context-free'}, layer {L}, m={m})")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return out


def fig_theory_vs_sim(M, rep, L, path):
    x = M[(M.rep == rep) & (M.layer == L)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, m in zip(axes, sorted(x.m.unique())):
        s = x[x.m == m]
        ax.scatter(s[f"{TH}_err"], s.sim_err, s=12, c=[TCOL[t] for t in s.tier], label="SI.34 unbiased")
        ax.scatter(s["th_plugin_eq1_err"], s.sim_err, s=8, marker="x", c="#555555", alpha=0.5, label="Eq.1 plug-in")
        ax.plot([0, 0.6], [0, 0.6], "k--", lw=0.8)
        ax.set_title(f"m={m}: r={corr(s[f'{TH}_err'], s.sim_err):.3f}, MAE={np.mean(np.abs(s[f'{TH}_err'] - s.sim_err)):.3f}\n"
                     f"Eq.1 plug-in: r={corr(s.th_plugin_eq1_err, s.sim_err):.3f}, MAE={np.mean(np.abs(s.th_plugin_eq1_err - s.sim_err)):.3f}", fontsize=8)
        ax.set_xlabel("theory error")
    axes[0].set_ylabel("simulated prototype error")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Theory vs simulated prototype learner on LLM word manifolds ({rep}, layer {L})")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_asymmetry(M, rep, L, path):
    x = M[(M.rep == rep) & (M.layer == L) & (M.tier != "control")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    out = {}
    for ax, m in zip(axes, sorted(x.m.unique())):
        s = x[x.m == m]
        pred = s[f"{TH}_err_b"] - s[f"{TH}_err_a"]  # >0: theory says class a easier
        sim = s.sim_err_b - s.sim_err_a
        obs = s.llm_acc_a - s.llm_acc_b
        ax.scatter(pred, obs, s=12, c=[TCOL[t] for t in s.tier])
        ra, rs = corr(pred, obs), corr(sim, obs)
        out[m] = dict(r_theory=ra, r_sim=rs, r_theory_sim=corr(pred, sim))
        ax.set_title(f"m={m}: r(theory,LLM)={ra:.2f}; r(sim,LLM)={rs:.2f}", fontsize=9)
        ax.set_xlabel("theory: err_b - err_a")
        ax.axhline(0, c="k", lw=0.5)
        ax.axvline(0, c="k", lw=0.5)
    axes[0].set_ylabel("LLM: acc_a - acc_b")
    fig.suptitle("Per-class asymmetry (which category of a pair is harder)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return out


def fig_baselines(C, layers_sel, path):
    preds = ["theory (SI.34, unbiased)", "theory (Eq.1, plug-in)", "simulated prototype", "in-context prototype",
             "linear probe acc", "normalised centroid dist", "centroid cosine dist (centred)", "centroid cosine dist (raw)"]
    rep = "ip"
    L = layers_sel[rep]["apriori"]
    ms = sorted(C.m.unique())
    fig, axes = plt.subplots(2, len(ms), figsize=(4.3 * len(ms), 7), sharey=True)
    for i, subset in enumerate(("all", "noncontrol")):
        for j, m in enumerate(ms):
            ax = axes[i, j]
            c = C[(C.rep == rep) & (C.layer == L) & (C.m == m) & (C.method == "spearman") & (C.subset == subset)]
            c = c.set_index("predictor").reindex(preds)
            y = np.arange(len(preds))
            ax.barh(y, c.r, xerr=[c.r - c.lo, c.hi - c.r], color="#9ecae1", edgecolor="k", lw=0.5)
            ax.scatter(c.within_tier, y, marker="D", c="#d62728", s=18, zorder=3, label="within-tier ρ")
            ax.set_yticks(y)
            ax.set_yticklabels(preds, fontsize=8)
            ax.axvline(0, c="k", lw=0.5)
            ax.set_title(f"m={m}, {subset} tasks", fontsize=9)
            ax.invert_yaxis()
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Spearman ρ with LLM accuracy at a-priori layer {L} (in-prompt); bars: 95% bootstrap CI")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------------------------- main
def _clean(o):
    """Make nested dicts JSON-serialisable (numpy keys / scalars)."""
    if isinstance(o, dict):
        return {(k.item() if hasattr(k, "item") else k) if not isinstance(k, (str, int, float, bool)) else k: _clean(v)
                for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        return o.item()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    rdir = out_dir(cfg)
    fdir, tdir = rdir / "figures", rdir / "tables"
    fdir.mkdir(exist_ok=True)
    tdir.mkdir(exist_ok=True)
    tasks = load_tasks(cfg)
    layers = json.load(open(rdir / "behavior" / "layers.json"))
    concepts = pd.read_csv(cfg["concepts_file"])
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    tokc = {w: len(tok(" " + w, add_special_tokens=False).input_ids) for w in concepts.word}
    cov = task_covariates(tasks, concepts, tokc)

    tr = load_trials(rdir)
    # prompt-level label-bias calibration at the trial level (used by error consistency)
    _mg = tr.logp_correct - tr.logp_incorrect
    tr["s_cal"] = np.where(tr.query_class == "a", _mg, -_mg)
    tr["s_cal"] -= tr.groupby(["labelset", "task_id", "m", "set_idx", "swap"]).s_cal.transform("mean")
    tr["correct_cal"] = np.where(tr.query_class == "a", tr.s_cal > 0, tr.s_cal < 0).astype(float)
    llm, icp = llm_tables(tr)
    llm.to_csv(tdir / "llm_task_accuracy.csv", index=False)
    geo = pd.read_parquet(rdir / "geometry.parquet")
    M = build_merged(geo, llm, icp, layers, cov, "AB")
    M.to_parquet(tdir / "merged.parquet")
    C = corr_table(M)
    C.to_csv(tdir / "correlations.csv", index=False)
    Mf = build_merged(geo, llm, icp, layers, cov, "foobar")
    Cf = corr_table(Mf[Mf.rep == "ip"], n_boot=300) if len(Mf) else None
    if Cf is not None:
        Cf.to_csv(tdir / "correlations_foobar.csv", index=False)

    sel = pick_layers(M, C)
    LA = sel["ip"]["apriori"]
    summary = dict(model=cfg["model_name"], n_tasks=int(M.task_id.nunique()), layers_selected=sel)
    summary["split_half_cv_r_theory_llm_ip"] = split_half_layer_cv(M, "ip")

    # ---- behavior summary
    b = llm.groupby(["labelset", "tier", "m"]).agg(acc=("llm_acc", "mean"), acc_cal=("llm_acc_cal", "mean"),
                                                   pmass=("pmass", "mean")).reset_index()
    b.to_csv(tdir / "behavior_by_tier.csv", index=False)
    summary["behavior"] = {f"{r.labelset}|{r.tier}|m{r.m}": dict(acc=round(r.acc, 4), acc_cal=round(r.acc_cal, 4),
                                                                pmass=round(r.pmass, 3)) for r in b.itertuples()}
    # trial-level SE of LLM accuracy per task (binomial, n queries)
    summary["llm_task_acc_se_median"] = float(np.median(np.sqrt(llm.llm_acc * (1 - llm.llm_acc) / llm.n)))
    lab = llm.pivot_table(index=["task_id", "m"], columns="labelset", values="llm_acc")
    if "foobar" in lab:
        summary["r_AB_vs_foobar_task_acc"] = {int(m): corr(x.AB, x.foobar) for m, x in lab.groupby(level="m")}

    # ---- headline correlations at L* (in-prompt and context-free)
    head = C[(C.layer.isin([LA, sel["cf"]["apriori"]])) & (C.method.isin(["pearson", "spearman"]))]
    head = head[((head.rep == "ip") & (head.layer == LA)) | ((head.rep == "cf") & (head.layer == sel["cf"]["apriori"]))]
    head.to_csv(tdir / "headline_correlations.csv", index=False)

    # ---- does theory beat baselines? paired bootstrap of Spearman differences at L*, per m
    tests = []
    x = M[(M.rep == "ip") & (M.layer == LA)]
    for m, s in x.groupby("m"):
        for subset, ss in (("all", s), ("noncontrol", s[s.tier != "control"])):
            for name, (col, sign) in PRED.items():
                if col == "theory_acc":
                    continue
                d, lo, hi, p = boot_corr_diff(ss.theory_acc, sign * ss[col], ss.llm_acc, "spearman")
                tests.append(dict(m=m, subset=subset, baseline=name, rho_diff=d, lo=lo, hi=hi, p=p))
            d, lo, hi, p = boot_corr_diff(ss.theory_acc, ss.icp_acc, ss.llm_acc, "spearman")
            tests.append(dict(m=m, subset=subset, baseline="in-context prototype", rho_diff=d, lo=lo, hi=hi, p=p))
    pd.DataFrame(tests).to_csv(tdir / "theory_vs_baselines_tests.csv", index=False)

    # ---- learning-curve test: does the theory predict how much each task gains from more shots?
    ms_ = sorted(x.m.unique())
    if len(ms_) >= 2:
        lo_m, hi_m = ms_[0], ms_[-1]
        piv = x[x.tier != "control"].pivot_table(index="task_id", columns="m",
                                                  values=["llm_acc", "theory_acc", "sim_acc", "icp_acc"])
        gain = {k: piv[(k, hi_m)] - piv[(k, lo_m)] for k in ("llm_acc", "theory_acc", "sim_acc", "icp_acc")}
        summary["gain_m%d_to_m%d" % (lo_m, hi_m)] = dict(
            mean_gain={k: float(v.mean()) for k, v in gain.items()},
            r_theory_llm=boot_corr(gain["theory_acc"], gain["llm_acc"], "spearman"),
            r_sim_llm=boot_corr(gain["sim_acc"], gain["llm_acc"], "spearman"),
            r_icp_llm=boot_corr(gain["icp_acc"], gain["llm_acc"], "spearman"))

    # ---- effective number of shots: the theory evaluated at a (continuous) m_eff that best matches the LLM.
    # SNR depends on m only through 1/m terms, so the formula is well defined for non-integer m.
    from geometry.theory import H as _H, snr_terms as _snr_terms
    from scipy.optimize import minimize_scalar

    class _G:  # light-weight geometry record built from the stored columns
        def __init__(self, row, side):
            for k in ("signal", "bias", "Da", "sn_a", "sn_b", "nn"):
                setattr(self, k, row[f"unbiased_{side}_{k}"])
            self.R2_ratio = self.bias + 1
            other = "b" if side == "a" else "a"
            self.Db = row[f"unbiased_{other}_Da"]

    def theory_acc_at(rows, m_eff):
        out = []
        for _, r in rows.iterrows():
            e = []
            for side in ("a", "b"):
                mu, var = _snr_terms(_G(r, side), m_eff, "si34")
                var = max(var, 1 / (getattr(_G(r, side), "Da") * m_eff))
                e.append(float(_H(mu / np.sqrt(var))))
            out.append(1 - np.mean(e))
        return np.array(out)

    meff, meff_cal, th_meff = {}, {}, {}
    for m, s in x.groupby("m"):
        s = s[s.tier != "control"]
        for target, store in (("llm_acc", meff), ("llm_acc_cal", meff_cal)):
            y = s[target].values
            res = minimize_scalar(lambda lm: np.mean((theory_acc_at(s, np.exp(lm)) - y) ** 2),
                                  bounds=(np.log(0.02), np.log(50)), method="bounded")
            store[int(m)] = dict(m_eff=float(np.exp(res.x)), rmse=float(np.sqrt(res.fun)),
                                 rmse_at_true_m=float(np.sqrt(np.mean((s.theory_acc.values - y) ** 2))))
            if target == "llm_acc":
                th_meff.update({(t, m): v for t, v in zip(s.task_id, theory_acc_at(s, np.exp(res.x)))})
    summary["m_eff"] = meff
    summary["m_eff_calibrated"] = meff_cal

    # ---- correlations with the label-bias-calibrated LLM accuracy (secondary target)
    summary["r_theory_vs_llm_cal"] = {int(m): dict(
        all=corr(s.theory_acc, s.llm_acc_cal, "spearman"),
        noncontrol=corr(s[s.tier != "control"].theory_acc, s[s.tier != "control"].llm_acc_cal, "spearman"),
        within_tier=within_group_corr(s.theory_acc, s.llm_acc_cal, s.tier, "spearman"))
        for m, s in x.groupby("m")}

    # ---- nested regressions (non-control tasks, a-priori layer): 10-fold CV R^2
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold, cross_val_predict

    specs = {"theory": ["theory_acc"], "probe": ["probe_acc"], "cos_centred": ["cos_dist_centered"],
             "norm_dist": ["norm_dist"], "icp": ["icp_acc"], "theory+probe": ["theory_acc", "probe_acc"],
             "theory+cos_centred": ["theory_acc", "cos_dist_centered"],
             "theory+norm_dist": ["theory_acc", "norm_dist"], "theory+icp": ["theory_acc", "icp_acc"],
             "tier only": ["tier_easy", "tier_medium"], "tier+theory": ["tier_easy", "tier_medium", "theory_acc"],
             "freq+tok": ["zipf_mean", "zipf_absdiff", "multitoken_frac"],
             "freq+tok+theory": ["zipf_mean", "zipf_absdiff", "multitoken_frac", "theory_acc"]}
    reg = []
    for m, s in x.groupby("m"):
        s = s[s.tier != "control"].copy()
        s["tier_easy"], s["tier_medium"] = (s.tier == "easy").astype(float), (s.tier == "medium").astype(float)
        y = s.llm_acc.values
        for name, cols in specs.items():
            X = s[cols].values
            if not np.isfinite(X).all():
                continue
            pred = cross_val_predict(LinearRegression(), X, y, cv=KFold(min(10, len(y)), shuffle=True, random_state=0))
            reg.append(dict(m=m, model=name, cv_r2=1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)))
    R = pd.DataFrame(reg)
    R.to_csv(tdir / "nested_regressions.csv", index=False)
    summary["cv_r2"] = R.pivot(index="model", columns="m", values="cv_r2").round(3).to_dict()

    # ---- trial-level error consistency between LLM and in-context prototype rule
    EC = error_consistency(tr, layers)
    EC.to_csv(tdir / "error_consistency.csv", index=False)
    ecn = EC[EC.tier != "control"]
    kap = {int(m): {L: float(np.nanmean(s[f"kappa_L{L}"])) for L in layers} for m, s in ecn.groupby("m")}
    rmg = {int(m): {L: float(np.nanmean(s[f"rmargin_L{L}"])) for L in layers} for m, s in ecn.groupby("m")}
    kapc = {int(m): {L: float(np.nanmean(s[f"kappacal_L{L}"])) for L in layers} for m, s in ecn.groupby("m")}
    self_k = {int(m): float(np.nanmean(s.kappa_llm_AB_vs_foobar)) for m, s in ecn.groupby("m")} \
        if "kappa_llm_AB_vs_foobar" in ecn else {}
    summary["error_consistency"] = dict(
        kappa_at_Lstar={m: v[LA] for m, v in kap.items()}, kappa_best_layer={m: max(v, key=v.get) for m, v in kap.items()},
        kappa_best={m: max(v.values()) for m, v in kap.items()}, kappa_llm_self_AB_vs_foobar=self_k,
        margin_rho_at_Lstar={m: v[LA] for m, v in rmg.items()},
        kappa_calibrated_llm_at_Lstar={m: v[LA] for m, v in kapc.items()},
        kappa_llm_self_calibrated={int(m): float(np.nanmean(s.kappa_llmcal_AB_vs_foobar)) for m, s in ecn.groupby("m")},
        kappa_calibrated_llm_best={m: max(v.values()) for m, v in kapc.items()})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for m in sorted(kap):
        axes[0].plot(layers, [kap[m][L] for L in layers], c=MCOL.get(m, "k"), label=f"m={m}")
        if m in self_k:
            axes[0].axhline(self_k[m], c=MCOL.get(m, "k"), ls=":", lw=1)
        axes[1].plot(layers, [rmg[m][L] for L in layers], c=MCOL.get(m, "k"), label=f"m={m}")
    axes[0].set_ylabel("error consistency κ (LLM vs prototype)")
    axes[1].set_ylabel("Spearman ρ, LLM margin vs prototype margin")
    for ax in axes:
        ax.set_xlabel("layer")
        ax.axvline(LA, c="k", lw=0.6, alpha=0.4)
        ax.axhline(0, c="k", lw=0.5)
    axes[0].legend(fontsize=8)
    axes[0].set_title("trial-level agreement (dotted: LLM A/B vs foo/bar self-consistency)", fontsize=9)
    axes[1].set_title("within-task trial-by-trial margin correlation", fontsize=9)
    fig.tight_layout()
    fig.savefig(fdir / "error_consistency.png", dpi=140)
    plt.close(fig)

    ST = static_trial_prototype(tr, tasks, cfg, LA)
    ST.to_csv(tdir / "static_trial_prototype.csv", index=False)
    summary["error_consistency"]["static_word_vectors"] = {
        int(m): {c: float(np.nanmean(s[c])) for c in ST.columns if c.startswith(("kappa", "acc"))}
        for m, s in ST.groupby("m")}

    # ---- positional heuristics (recency / alternation)
    OE = order_effects(tr, tasks, cfg, layers, LA)
    OE.to_csv(tdir / "order_effects.csv", index=False)
    summary["order_effects"] = OE.round(4).to_dict("records")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for col, c, lab in (("llm_acc", "k", "LLM"), ("icp_acc", "#9467bd", f"in-context prototype (L{LA})")):
        for match, ls in ((True, "-"), (False, "--")):
            s = OE[OE.query_matches_last == match]
            ax.plot(s.m, s[col], ls, marker="o", c=c,
                    label=f"{lab}, query class {'=' if match else '≠'} last example's class")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10])
    ax.set_xticklabels([1, 2, 5, 10])
    ax.axhline(0.5, c="k", lw=0.5)
    ax.set_xlabel("m")
    ax.set_ylabel("accuracy (non-control tasks)")
    ax.legend(fontsize=6.5)
    ax.set_title("Positional heuristics: recency / alternation", fontsize=10)
    fig.tight_layout()
    fig.savefig(fdir / "order_effects.png", dpi=140)
    plt.close(fig)

    # ---- item-level: geometric typicality vs LLM accuracy on individual query words (within task)
    IT = item_level(tr, tasks, out_dir(cfg, "cache"), LA, sorted(M.m.unique()))
    IT.to_csv(tdir / "item_level.csv", index=False)
    summary["item_level_rho_mean"] = {f"{rep}|m{m}": dict(mean=float(s.rho.mean()), sem=float(s.rho.sem()),
                                                          frac_pos=float((s.rho > 0).mean()),
                                                          llm_self_ceiling=float(s.rho_llm_AB_vs_foobar.mean()))
                                      for (rep, m), s in IT.groupby(["rep", "m"])}

    # ---- controls
    ctrl = M[(M.rep == "ip") & (M.layer == LA) & (M.tier == "control")]
    summary["controls"] = ctrl.groupby("m")[["llm_acc", "theory_acc", "sim_acc", "icp_acc", "probe_acc"]].mean().round(4).to_dict()
    # frequency / tokenisation confounds
    conf = []
    for m, s in x.groupby("m"):
        s = s[s.tier != "control"]
        conf.append(dict(m=m, r_llm_zipfmean=corr(s.zipf_mean, s.llm_acc, "spearman"),
                         r_llm_zipfdiff=corr(s.zipf_absdiff, s.llm_acc, "spearman"),
                         r_llm_multitoken=corr(s.multitoken_frac, s.llm_acc, "spearman"),
                         r_theory_llm=corr(s.theory_acc, s.llm_acc),
                         partial_r_theory_llm_given_freq_tok=partial_corr(
                             s.theory_acc, s.llm_acc, s[["zipf_mean", "zipf_absdiff", "multitoken_frac"]].values),
                         partial_r_theory_llm_given_tier=partial_corr(
                             s.theory_acc, s.llm_acc, pd.get_dummies(s.tier).values[:, 1:].astype(float))))
    pd.DataFrame(conf).to_csv(tdir / "confounds.csv", index=False)
    summary["confounds"] = conf

    # ---- failure analysis: residual = LLM acc - theory evaluated at the fitted m_eff (per m), at L*.
    # (Using the m_eff fit rather than a linear fit absorbs the convex theory->LLM mapping.)
    fails = []
    for m, s in x.groupby("m"):
        s = s[s.tier != "control"].copy()
        s["theory_meff"] = [th_meff[(t, m)] for t in s.task_id]
        s["resid"] = s.llm_acc - s.theory_meff
        s["m"] = m
        fails.append(s[["task_id", "name", "tier", "kind", "m", "llm_acc", "theory_acc", "theory_meff", "sim_acc",
                        "icp_acc", "probe_acc", "resid", "zipf_mean", "multitoken_frac", "geo_signal", "geo_Da",
                        "geo_sn_a", "geo_absbias"]])
    F = pd.concat(fails)
    F.to_csv(tdir / "residuals.csv", index=False)
    Fa = F.groupby(["task_id", "name", "tier", "kind"]).resid.mean().sort_values()
    summary["worst_overpredicted"] = Fa.head(8).round(3).reset_index().to_dict("records")
    summary["worst_underpredicted"] = Fa.tail(8).round(3).reset_index().to_dict("records")
    summary["resid_by_kind"] = F.groupby("kind").resid.agg(["mean", "sem", "count"]).round(3).to_dict("index")
    summary["resid_by_tier"] = F.groupby("tier").resid.agg(["mean", "sem", "count"]).round(3).to_dict("index")
    summary["resid_spearman_with"] = {c: corr(F[c], F.resid, "spearman") for c in
                                      ("zipf_mean", "multitoken_frac", "geo_signal", "geo_Da", "geo_sn_a",
                                       "geo_absbias", "probe_acc", "theory_meff")}

    # ---- figures
    fig_corr_vs_layer(C, sel, fdir / "corr_vs_layer.png", "all")
    fig_corr_vs_layer(C, sel, fdir / "corr_vs_layer_noncontrol.png", "noncontrol")
    fig_corr_vs_layer(C, sel, fdir / "corr_vs_layer_withintier.png", "all", field="within_tier",
                      title_extra=" — within-tier (tier means removed)")
    fig_scatter(M, "ip", LA, fdir / "scatter_theory_vs_llm_ip.png")
    fig_scatter(M, "cf", sel["cf"]["apriori"], fdir / "scatter_theory_vs_llm_cf.png")
    fig_scatter(M, "ip", LA, fdir / "scatter_icp_vs_llm.png", "icp_acc", "in-context prototype accuracy")
    fig_acc_vs_m(M, llm, "ip", LA, fdir / "acc_vs_m.png")
    summary["geometry_terms"] = {f"m{m}": fig_geometry_terms(M, "ip", LA, m, fdir / f"geometry_terms_m{m}.png")
                                 for m in sorted(M.m.unique())}
    fig_theory_vs_sim(M, "ip", LA, fdir / "theory_vs_sim_ip.png")
    summary["asymmetry"] = fig_asymmetry(M, "ip", LA, fdir / "asymmetry.png")
    fig_baselines(C, sel, fdir / "baselines.png")
    if Cf is not None:
        fig_corr_vs_layer(Cf, {"ip": sel["ip"]}, fdir / "corr_vs_layer_foobar.png", "all", title_extra=" — foo/bar labels")
    # residual figure
    fig, ax = plt.subplots(figsize=(8, 7))
    show = pd.concat([Fa.head(12), Fa.tail(12)])
    ax.barh(range(len(show)), show.values, color=[TCOL[t] for t in show.index.get_level_values("tier")])
    ax.set_yticks(range(len(show)))
    ax.set_yticklabels([f"{n} [{k}]" for n, k in zip(show.index.get_level_values("name"), show.index.get_level_values("kind"))], fontsize=7)
    ax.axvline(0, c="k", lw=0.5)
    ax.set_xlabel("LLM accuracy − theory at fitted m_eff (mean over m)")
    ax.set_title(f"Largest theory failures (in-prompt, layer {LA}); colour = tier")
    fig.tight_layout()
    fig.savefig(fdir / "failures.png", dpi=140)
    plt.close(fig)

    summary = _clean(summary)
    json.dump(summary, open(rdir / "summary.json", "w"), indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
