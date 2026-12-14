"""Analyses added for the final report (after the interim TF feedback).

(A) Task difficulty: plain centroid distance vs Mahalanobis distance vs the full Sorscher theory.
    For each task (in-prompt manifolds, a-priori layer L*, every m):
      * centroid distance       ||mu_a - mu_b|| / sqrt(mean total variance)        (= sqrt of norm_dist)
      * projected Mahalanobis   d' = ||mu_a - mu_b|| / sqrt((var_a + var_b) / 2), variances of the words projected
                                on the unit vector joining the two centroids (the TF's definition)
      * full Mahalanobis        sqrt(Delta^T Sigma^-1 Delta), Sigma = pooled within-class covariance with
                                Ledoit-Wolf shrinkage (computed in sample space via the Woodbury identity)
      * theory                  Eq. SI.34 with unbiased geometry (zero free parameters)
    Rank order: Spearman rho with LLM accuracy (non-control tasks, and within tier), paired bootstrap vs theory.
    Quantitative: (i) the theory's zero-parameter error (MAE, Pearson r) and (ii) 10-fold CV R^2 where every
    predictor gets the same two-parameter link, acc = 1 - H(a * x + b), fitted on the training folds.

(B) Exemplar model (Nosofsky's GCM) at the trial level, on the exact support sets shown to the LLM:
      evidence_a = log sum_{i in a} exp(-c d_i^2 / s) - log sum_{i in b} exp(-c d_i^2 / s)
    with d_i the distance from the query to support example i (static in-prompt vectors at L*) and s the task's
    mean query-support squared distance. c -> 0 recovers the prototype rule; c -> inf is nearest neighbour.
(C) Whitened ("feature-weighted") prototype: the prototype rule after whitening the representation space with a
    shrinkage estimate of the covariance of all words (task-independent), i.e. a Mahalanobis prototype rule.
    (B) and (C) use the readout of analysis/tf_followups.py: logistic on [standardised evidence, label-token bias,
    last-example label], 5-fold CV over tasks, c chosen on the training folds; scored on held-out agreement with
    the LLM's choice. Noise ceiling: agreement of the LLM with itself across label sets (A/B vs foo/bar).

Outputs: results/comparison/final_difficulty.csv, final_difficulty_tests.csv, final_quant.csv,
         final_learning_rules.csv, final_difficulty.png, final_learning_rules.png
Run    : python -m analysis.final_analyses --configs config/qwen2.5-1.5b.yaml config/qwen2.5-3b.yaml config/qwen2.5-7b.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.model_selection import GroupKFold, KFold

from analysis.analyze import load_trials
from analysis.compute_geometry import load_rep
from analysis.stats import boot_corr, boot_corr_diff, corr, within_group_corr
from analysis.tf_followups import design, fit_logistic, standardise
from behavior.prompts import draw_support_sets
from extraction.model_utils import load_config, load_tasks, out_dir

OUT = Path("results/comparison")
C_GRID = [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
PRED = {  # column -> label
    "centroid_dist": "centroid distance",
    "proj_mahal": "Mahalanobis (projected, d')",
    "proj_mahal_cv": "d' (cross-fitted direction)",
    "full_mahal": "Mahalanobis (full, shrinkage)",
    "theory_acc": "full theory (SNR)",
}


# ----------------------------------------------------------------------------- (A) task difficulty
def lw_shrinkage(Xc):
    """Ledoit-Wolf shrinkage intensity for centered data Xc (n x d), computed from the n x n Gram matrix."""
    n, d = Xc.shape
    K = Xc @ Xc.T
    trS = np.trace(K) / n
    mu = trS / d
    S2 = np.sum(K * K) / n**2  # ||S||_F^2
    delta2 = (S2 - 2 * mu * trS + mu**2 * d) / d
    xn2 = np.diag(K)
    xSx = np.sum(K * K, axis=1) / n  # x_k^T S x_k
    beta2 = np.sum(xn2**2 - 2 * xSx + S2) / n**2 / d
    s = min(beta2, delta2) / delta2 if delta2 > 0 else 1.0
    return float(s), float(mu), K


def mahalanobis_pair(Xa, Xb):
    mua, mub = Xa.mean(0), Xb.mean(0)
    D = mua - mub
    dist = np.linalg.norm(D)
    u = D / dist
    pa, pb = Xa @ u, Xb @ u
    proj = dist / np.sqrt(0.5 * (pa.var(ddof=1) + pb.var(ddof=1)))
    Xc = np.vstack([Xa - mua, Xb - mub])
    n = len(Xc)
    s, mu, K = lw_shrinkage(Xc)
    a, b = s * mu, (1 - s)  # Sigma = a I + b Xc^T Xc / n
    v = Xc @ D
    quad = (D @ D - v @ np.linalg.solve(a * n / b * np.eye(n) + K, v)) / a
    tot = 0.5 * ((Xa - mua).var(0, ddof=1).sum() + (Xb - mub).var(0, ddof=1).sum())
    # cross-fitted d': direction from one half of the words, separation and spread from the other half
    rng = np.random.default_rng(0)
    cf = []
    for _ in range(20):
        ia, ib = rng.permutation(len(Xa)), rng.permutation(len(Xb))
        ha, hb = len(Xa) // 2, len(Xb) // 2
        for (A1, A2, B1, B2) in ((ia[:ha], ia[ha:], ib[:hb], ib[hb:]), (ia[ha:], ia[:ha], ib[hb:], ib[:hb])):
            u1 = Xa[A1].mean(0) - Xb[B1].mean(0)
            u1 /= np.linalg.norm(u1)
            qa, qb = Xa[A2] @ u1, Xb[B2] @ u1
            cf.append((qa.mean() - qb.mean()) / np.sqrt(0.5 * (qa.var(ddof=1) + qb.var(ddof=1))))
    return dict(centroid_dist=dist / np.sqrt(tot), proj_mahal=proj, proj_mahal_cv=float(np.mean(cf)),
                full_mahal=float(np.sqrt(max(quad, 0))), shrinkage=s)


def difficulty_table(cfg):
    rdir, cdir = out_dir(cfg), out_dir(cfg, "cache")
    LA = json.load(open(rdir / "summary.json"))["layers_selected"]["ip"]["apriori"]
    tasks = {t["id"]: t for t in load_tasks(cfg)}
    M = pd.read_parquet(rdir / "tables" / "merged.parquet")
    M = M[(M.rep == "ip") & (M.layer == LA)].copy()
    rows = []
    for m in sorted(M.m.unique()):
        vec = load_rep(cdir, "ip", int(m), LA)
        for tid in M[M.m == m].task_id:
            t = tasks[tid]
            Xa = np.stack([vec[w] for w in t["words_a"] if w in vec])
            Xb = np.stack([vec[w] for w in t["words_b"] if w in vec])
            rows.append(dict(task_id=tid, m=int(m), **mahalanobis_pair(Xa, Xb)))
    D = M.merge(pd.DataFrame(rows), on=["task_id", "m"])
    D["model"] = cfg["model_tag"]
    D["theory_snr"] = D.th_unbiased_si34_snr
    return D[["model", "task_id", "tier", "m", "llm_acc", "llm_acc_cal", "theory_acc", "theory_snr", "sim_acc",
              "norm_dist", "centroid_dist", "proj_mahal", "proj_mahal_cv", "full_mahal", "shrinkage"]]


def H(x):
    return norm.sf(x)


def fit_link(x, y):
    """acc = 1 - H(a x + b) by least squares."""
    def loss(p):
        return np.sum((y - (1 - H(p[0] * x + p[1]))) ** 2)
    x0 = np.array([1.0 / (np.std(x) + 1e-9), -np.mean(x) / (np.std(x) + 1e-9)])
    return minimize(loss, x0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6, fatol=1e-10)).x


def difficulty_stats(D):
    rank, tests, quant = [], [], []
    for (mo, m), s in D.groupby(["model", "m"]):
        nc = s[s.tier != "control"]
        y = nc.llm_acc.values
        for col, lab in PRED.items():
            r, lo, hi = boot_corr(nc[col], y, "spearman", 1000)
            rank.append(dict(model=mo, m=m, predictor=lab, rho=r, lo=lo, hi=hi,
                             rho_within_tier=within_group_corr(nc[col], y, nc.tier, "spearman")))
            if col != "theory_acc":
                d, lo, hi, p = boot_corr_diff(nc.theory_acc, nc[col], y, "spearman")
                tests.append(dict(model=mo, m=m, baseline=lab, rho_theory_minus_baseline=d, lo=lo, hi=hi, p=p))
        # quantitative: same 2-parameter link for every predictor, 10-fold CV
        xs = {"centroid distance": nc.centroid_dist.values, "Mahalanobis (projected, d')": nc.proj_mahal.values,
              "Mahalanobis (full, shrinkage)": nc.full_mahal.values, "full theory (SNR)": nc.theory_snr.values}
        for lab, x in xs.items():
            pred = np.zeros_like(y)
            for tr, te in KFold(10, shuffle=True, random_state=0).split(x):
                a, b = fit_link(x[tr], y[tr])
                pred[te] = 1 - H(a * x[te] + b)
            quant.append(dict(model=mo, m=m, predictor=lab, fit="2-param link, 10-fold CV",
                              r2=1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2),
                              mae=np.mean(np.abs(y - pred))))
        quant.append(dict(model=mo, m=m, predictor="full theory (SNR)", fit="zero parameters",
                          r2=1 - np.sum((y - nc.theory_acc) ** 2) / np.sum((y - y.mean()) ** 2),
                          mae=np.mean(np.abs(y - nc.theory_acc)), pearson=corr(nc.theory_acc, y)))
    return pd.DataFrame(rank), pd.DataFrame(tests), pd.DataFrame(quant)


def fit_link_m(x, lm, y):
    def loss(p):
        return np.sum((y - (1 - H(p[0] * x + p[1] * lm + p[2]))) ** 2)
    best = None
    for b0 in (0.0, 0.5, 1.0):
        x0 = np.array([1.0 / (np.std(x) + 1e-9), b0, -np.mean(x) / (np.std(x) + 1e-9)])
        r = minimize(loss, x0, method="Nelder-Mead", options=dict(maxiter=8000, xatol=1e-7, fatol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def pooled_quant(D):
    """Across m pooled: one link fitted over all m. Distance measures get an extra fitted log(m) term."""
    out = []
    for mo, s in D[D.tier != "control"].groupby("model"):
        y = s.llm_acc.values
        g = s.task_id.values
        xs = {"centroid distance": s.centroid_dist.values, "Mahalanobis (projected, d')": s.proj_mahal.values,
              "Mahalanobis (full, shrinkage)": s.full_mahal.values, "full theory (SNR)": s.theory_snr.values}
        for lab, x in xs.items():
            pred = np.zeros_like(y)
            for tr, te in GroupKFold(10).split(x, y, g):
                a, b = fit_link(x[tr], y[tr])
                pred[te] = 1 - H(a * x[te] + b)
            lm = np.log(s.m.values)
            pm = np.zeros_like(y)
            for tr, te in GroupKFold(10).split(x, y, g):
                a, b, c = fit_link_m(x[tr], lm[tr], y[tr])
                pm[te] = 1 - H(a * x[te] + b * lm[te] + c)
            r2 = lambda p: 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
            out.append(dict(model=mo, predictor=lab, r2_pooled_over_m=r2(pred), r2_pooled_with_logm_term=r2(pm)))
        out.append(dict(model=mo, predictor="full theory (SNR)", r2_pooled_over_m=np.nan,
                        r2_pooled_zero_param=1 - np.sum((y - s.theory_acc) ** 2) / np.sum((y - y.mean()) ** 2)))
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- (B, C) learning rules
def whitener(vec, shrink=None):
    """Return f(x) = Sigma_shr^{-1/2} x for the covariance of all words (Ledoit-Wolf shrinkage)."""
    W = list(vec)
    X = np.stack([vec[w] for w in W])
    mu0 = X.mean(0)
    Xc = X - mu0
    s, mu, K = lw_shrinkage(Xc)
    if shrink is not None:
        s = shrink
    n = len(Xc)
    lam, U = np.linalg.eigh(K / n)  # nonzero eigenvalues of S = Xc^T Xc / n
    keep = lam > 1e-10 * lam.max()
    lam, U = lam[keep], U[:, keep]
    V = Xc.T @ U / np.sqrt(lam * n)  # d x k orthonormal eigenvectors of S
    sc = ((1 - s) * lam + s * mu) ** -0.5
    iso = (s * mu) ** -0.5

    def f(x):
        c = V.T @ x
        return V @ (sc * c) + iso * (x - V @ c)

    return {w: f(vec[w]) for w in W}, s


def trial_dists(cfg, m, d, tmap, vec):
    """Per trial: squared distances from the query to each support example, and class membership."""
    b = cfg["behavior"]
    sets = {}
    for tid in d.task_id.unique():
        for s in draw_support_sets(tmap[tid], m, b["n_support_sets"], b["queries_per_class"], cfg["seed"]):
            if all(w in vec for w, _ in s.support):
                sets[(tid, s.set_idx)] = (np.stack([vec[w] for w, _ in s.support]),
                                          np.array([c == "a" for _, c in s.support]))
    out = []
    for r in d.itertuples():
        S = sets.get((r.task_id, r.set_idx))
        if S is None or r.query not in vec:
            out.append(None)
            continue
        X, cls = S
        out.append((np.sum((X - vec[r.query]) ** 2, 1), cls, X))
    return out


def proto_evidence(feats, vec_q=None):
    z = np.full(len(feats), np.nan)
    for k, f in enumerate(feats):
        if f is None:
            continue
        d2, cls, X = f
        # ||q - mu_b||^2 - ||q - mu_a||^2 from the support distances: mean d2 minus within-class spread
        e = []
        for c in (cls, ~cls):
            Xc = X[c]
            e.append(d2[c].mean() - np.sum((Xc - Xc.mean(0)) ** 2) / len(Xc))
        z[k] = e[1] - e[0]
    return z


def exemplar_evidence(feats, c, scale):
    z = np.full(len(feats), np.nan)
    for k, f in enumerate(feats):
        if f is None:
            continue
        d2, cls, _ = f
        a = -c * d2 / scale[k]
        z[k] = logsumexp(a[cls]) - logsumexp(a[~cls])
    return z


def kappa_by_task(c1, c2, grp):
    """Error consistency (Cohen's kappa on correct/incorrect), computed per task and averaged."""
    ks = []
    for g in np.unique(grp):
        s = grp == g
        a, b = c1[s].astype(bool), c2[s].astype(bool)
        ok = np.isfinite(c1[s]) & np.isfinite(c2[s])
        a, b = a[ok], b[ok]
        if len(a) < 10:
            continue
        pa, pb = a.mean(), b.mean()
        cexp = pa * pb + (1 - pa) * (1 - pb)
        if cexp >= 1:
            continue
        ks.append(((a == b).mean() - cexp) / (1 - cexp))
    return float(np.mean(ks))


def cv_readout(Z, d, y, grp, last=True):
    """Z: dict param -> evidence. Choose param on train folds by log-likelihood; return held-out predictions."""
    pred = np.zeros(len(y))
    picked = []
    for tr, te in GroupKFold(5).split(y, y, grp):
        best = None
        for g, z in Z.items():
            X = design(z, d, last)
            beta = fit_logistic(X[tr], y[tr])
            t = X[tr] @ beta
            ll = np.sum(np.logaddexp(0, t) - y[tr] * t)
            if best is None or ll < best[0]:
                best = (ll, g, beta)
        _, g, beta = best
        picked.append(g)
        pred[te] = 1 / (1 + np.exp(-(design(Z[g], d, last)[te] @ beta)))
    return pred, picked


def learning_rules(cfg):
    rdir, cdir = out_dir(cfg), out_dir(cfg, "cache")
    LA = json.load(open(rdir / "summary.json"))["layers_selected"]["ip"]["apriori"]
    tmap = {t["id"]: t for t in load_tasks(cfg)}
    tr = load_trials(rdir)
    tr = tr[tr.tier != "control"].reset_index(drop=True)
    mg = tr.logp_correct - tr.logp_incorrect
    tr["chose_a"] = (np.where(tr.query_class == "a", mg, -mg) > 0).astype(float)
    key = ["task_id", "m", "set_idx", "swap", "query"]
    fb = tr[tr.labelset == "foobar"][key + ["chose_a"]].rename(columns={"chose_a": "chose_a_fb"})
    tr = tr[tr.labelset == "AB"].merge(fb, on=key, how="left").reset_index(drop=True)
    b = cfg["behavior"]
    last = {}
    for m in tr.m.unique():
        for tid in tr.task_id.unique():
            for s in draw_support_sets(tmap[tid], int(m), b["n_support_sets"], b["queries_per_class"], cfg["seed"]):
                last[(tid, int(m), s.set_idx)] = s.support[-1][1]
    tr["last_a"] = [1.0 if last[(t, int(m), s)] == "a" else -1.0 for t, m, s in zip(tr.task_id, tr.m, tr.set_idx)]
    rows = []
    for m in sorted(tr.m.unique()):
        d = tr[tr.m == int(m)].reset_index(drop=True)
        vec = load_rep(cdir, "ip", int(m), LA)
        wvec, s_shr = whitener(vec)
        F = trial_dists(cfg, int(m), d, tmap, vec)
        Fw = trial_dists(cfg, int(m), d, tmap, wvec)
        ok = np.array([f is not None for f in F])
        d = d[ok].reset_index(drop=True)
        F = [f for f, o in zip(F, ok) if o]
        Fw = [f for f, o in zip(Fw, ok) if o]
        grp, y = d.task_id.values, d.chose_a.values
        scale = pd.Series([f[0].mean() for f in F]).groupby(grp).transform("mean").values
        zp = standardise(proto_evidence(F), grp)
        zw = standardise(proto_evidence(Fw), grp)
        Zex = {c: standardise(exemplar_evidence(F, c, scale), grp) for c in C_GRID}
        ceiling = np.nanmean((d.chose_a_fb.values > 0.5) == (y > 0.5))
        qa = d.query_class.values == "a"
        llm_c = d.correct.values.astype(float)
        fb_c = np.where(np.isfinite(d.chose_a_fb.values), ((d.chose_a_fb.values > 0.5) == qa).astype(float), np.nan)
        self_kappa = kappa_by_task(llm_c, fb_c, grp)
        variants = {"prototype": {0: zp}, "exemplar (GCM)": Zex, "whitened prototype": {0: zw}}
        for name, Z in variants.items():
            for lst in (False, True):
                pred, picked = cv_readout(Z, d, y, grp, last=lst)
                pc = np.clip(pred, 1e-9, 1 - 1e-9)
                rows.append(dict(model=cfg["model_tag"], m=int(m), rule=name, last_label=lst, n=len(y),
                                 agreement=np.mean((pred > 0.5) == (y > 0.5)),
                                 logloss=-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)),
                                 kappa=kappa_by_task(((pred > 0.5) == qa).astype(float), llm_c, grp),
                                 c_median=float(np.median(picked)) if name.startswith("exemplar") else np.nan,
                                 ceiling_AB_vs_foobar=ceiling, kappa_self_AB_vs_foobar=self_kappa,
                                 whiten_shrinkage=s_shr))
        print(cfg["model_tag"], "m", m, "learning rules done", flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
MODELS = ["qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b"]
SHORT = {"qwen2.5-1.5b": "1.5B", "qwen2.5-3b": "3B", "qwen2.5-7b": "7B"}
PCOL = {"centroid distance": "#9e9e9e", "Mahalanobis (projected, d')": "#4c78a8",
        "Mahalanobis (full, shrinkage)": "#72b7b2", "full theory (SNR)": "#d62728"}


def fig_difficulty(R, P, path):
    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    labs = list(PCOL)
    w = 0.2
    x0 = np.arange(len(MODELS))
    for j, field in enumerate(["rho", "rho_within_tier"]):
        ax = axes[j]
        for i, lab in enumerate(labs):
            g = R[R.predictor == lab].groupby("model")[field].agg(["mean", "sem"]).reindex(MODELS)
            ax.bar(x0 + (i - 1.5) * w, g["mean"], w, yerr=g["sem"], color=PCOL[lab], label=lab, capsize=2)
        ax.set_xticks(x0, [SHORT[m] for m in MODELS])
        ax.set_ylim(0.3 if j else 0.6, 1.0)
        ax.set_ylabel("Spearman $\\rho$ with LLM accuracy")
        ax.set_title(["(a) rank order, all tasks", "(b) rank order, within tier"][j], fontsize=12)
    ax = axes[2]
    for i, lab in enumerate(labs):
        q = P[(P.predictor == lab) & P.r2_pooled_over_m.notna()].set_index("model").reindex(MODELS)
        v = q.r2_pooled_over_m if lab == "full theory (SNR)" else q.r2_pooled_with_logm_term
        ax.bar(x0 + (i - 1.5) * w, v, w, color=PCOL[lab], label=lab)
    z = P[P.r2_pooled_zero_param.notna()].set_index("model").reindex(MODELS).r2_pooled_zero_param
    ax.plot(x0 + 1.5 * w, z.clip(lower=0.02), "k*", ms=13, label="theory, no fitting")
    for xi, zi in zip(x0, z):
        if zi < 0:
            ax.annotate(f"{zi:.2f}", (xi + 1.5 * w, 0.02), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=9)
    ax.set_xticks(x0, [SHORT[m] for m in MODELS])
    ax.set_ylim(0, 1)
    ax.set_ylabel("cross-validated $R^2$ (accuracy)")
    ax.set_title("(c) accuracy values, all $m$ pooled", fontsize=12)
    h, l = axes[2].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=10.5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_rules(L, path):
    plt.rcParams.update({"font.size": 12})
    cols = {"prototype": "#7f7f7f", "exemplar (GCM)": "#2ca02c", "whitened prototype": "#9467bd"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for ax, mo in zip(axes, MODELS):
        s = L[(L.model == mo) & L.last_label]
        for r, c in cols.items():
            x = s[s.rule == r].sort_values("m")
            ax.plot(x.m, x.kappa, "-o", c=c, ms=5, lw=1.8, label=r + " rule")
        x = s[s.rule == "prototype"].sort_values("m")
        ax.plot(x.m, x.kappa_self_AB_vs_foobar, ":", c="k", lw=1.8, label="LLM vs itself (A/B vs foo/bar labels)")
        ax.axhline(0, c="k", lw=0.5)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10], [1, 2, 5, 10])
        ax.minorticks_off()
        ax.set_title(f"Qwen2.5-{SHORT[mo]}", fontsize=12)
        ax.set_xlabel("examples per class ($m$)")
    axes[0].set_ylabel("error consistency $\\kappa$ with LLM")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=10.5, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--skip-rules", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfgs = [load_config(c) for c in args.configs]
    D = pd.concat([difficulty_table(c) for c in cfgs], ignore_index=True)
    D.to_csv(OUT / "final_difficulty.csv", index=False)
    R, T, Q = difficulty_stats(D)
    P = pooled_quant(D)
    R.to_csv(OUT / "final_difficulty_rank.csv", index=False)
    T.to_csv(OUT / "final_difficulty_tests.csv", index=False)
    Q.to_csv(OUT / "final_quant.csv", index=False)
    P.to_csv(OUT / "final_quant_pooled.csv", index=False)
    fig_difficulty(R, P, OUT / "final_difficulty.png")
    pd.set_option("display.width", 220)
    print(R.groupby(["model", "predictor"])[["rho", "rho_within_tier"]].mean().round(3))
    print(T.round(3).to_string(index=False))
    print(Q.pivot_table(index=["model", "predictor", "fit"], columns="m", values="r2").round(3))
    print(P.round(3).to_string(index=False))
    if args.skip_rules:
        L = pd.read_csv(OUT / "final_learning_rules.csv")
        fig_rules(L, OUT / "final_learning_rules.png")
    else:
        L = pd.concat([learning_rules(c) for c in cfgs], ignore_index=True)
        L.to_csv(OUT / "final_learning_rules.csv", index=False)
        fig_rules(L, OUT / "final_learning_rules.png")
        print(L.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
