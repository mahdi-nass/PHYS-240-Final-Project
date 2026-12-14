"""Follow-ups requested after the midterm (TF feedback).

(1) Same-examples comparison: theory vs the prototype rule run on EXACTLY the support sets shown to the LLM
    (static in-prompt word means at L*) vs the Monte-Carlo prototype learner vs the LLM, per task and m.
    Separates "theory fails to predict the prototype rule at small P" from "prototype rule != LLM".
(2) Order-weighted prototype rule: support example i (prompt position, 0 = first) gets weight
        w_i = 1 + p * exp(-i / tau) + r * exp(-(n-1-i) / tau)        (primacy p, recency r, tau = 2)
    and the class prototypes are weighted means. A logistic readout maps the (per-task standardised) prototype
    margin, plus optional label-token and last-example-label terms, to P(LLM picks class a). Evaluated by
    5-fold cross-validation over tasks on held-out trial-level agreement with the LLM's choice and log-loss.

Outputs: results/comparison/tf_same_examples.csv, tf_order_weighted.csv, tf_order_weighted_split.csv,
         tf_order_weighted.png
Run    : python -m analysis.tf_followups --configs config/qwen2.5-1.5b.yaml config/qwen2.5-3b.yaml config/qwen2.5-7b.yaml
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from analysis.analyze import load_trials
from analysis.compute_geometry import load_rep
from analysis.stats import corr
from behavior.prompts import draw_support_sets
from extraction.model_utils import load_config, load_tasks, out_dir

TAU = 2.0
GRID = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
VARIANTS = {  # name -> (order-weighted margin?, last-label term?)
    "prototype": (False, False),
    "prototype + last label": (False, True),
    "order-weighted prototype": (True, False),
    "order-weighted + last label": (True, True),
}


def same_examples(cfg):
    rdir = out_dir(cfg)
    LA = json.load(open(rdir / "summary.json"))["layers_selected"]["ip"]["apriori"]
    M = pd.read_parquet(rdir / "tables" / "merged.parquet")
    M = M[(M.rep == "ip") & (M.layer == LA) & (M.tier != "control")]
    st = pd.read_csv(rdir / "tables" / "static_trial_prototype.csv")[["task_id", "m", "acc_ip"]]
    d = M.merge(st, on=["task_id", "m"]).rename(columns={"acc_ip": "exact_proto_acc"})
    rows = []
    for m, x in d.groupby("m"):
        rows.append(dict(model=cfg["model_tag"], m=int(m), n_tasks=len(x),
                         theory=x.theory_acc.mean(), sim=x.sim_acc.mean(), exact_proto=x.exact_proto_acc.mean(),
                         llm=x.llm_acc.mean(), llm_cal=x.llm_acc_cal.mean(),
                         r_theory_exact=corr(x.theory_acc, x.exact_proto_acc),
                         mae_theory_exact=float(np.mean(np.abs(x.theory_acc - x.exact_proto_acc))),
                         r_exact_llm=corr(x.exact_proto_acc, x.llm_acc),
                         r_theory_llm=corr(x.theory_acc, x.llm_acc)))
    return pd.DataFrame(rows)


def trial_features(cfg, m, tr, tmap, vec):
    """Per trial: query-support dot products and the support Gram matrix, enough to evaluate any weighting."""
    b = cfg["behavior"]
    sets = {}
    for tid in tr.task_id.unique():
        for s in draw_support_sets(tmap[tid], m, b["n_support_sets"], b["queries_per_class"], cfg["seed"]):
            if all(w in vec for w, _ in s.support):
                X = np.stack([vec[w] for w, _ in s.support])
                cls = np.array([c == "a" for _, c in s.support])
                sets[(tid, s.set_idx)] = (X, X @ X.T, cls)
    feats = []
    for r in tr.itertuples():
        S = sets.get((r.task_id, r.set_idx))
        if S is None or r.query not in vec:
            feats.append(None)
            continue
        X, G, cls = S
        q = vec[r.query]
        feats.append((X @ q, G, cls))
    return feats


def weighted_margin(feats, p, rr):
    """||q - mu_b||^2 - ||q - mu_a||^2 with order-weighted prototypes (positive favours class a)."""
    out = np.full(len(feats), np.nan)
    for k, f in enumerate(feats):
        if f is None:
            continue
        qx, G, cls = f
        n = len(qx)
        i = np.arange(n)
        w = 1 + p * np.exp(-i / TAU) + rr * np.exp(-(n - 1 - i) / TAU)
        d = []
        for c in (cls, ~cls):
            wc = w * c / (w * c).sum()
            d.append(-2 * wc @ qx + wc @ G @ wc)
        out[k] = d[1] - d[0]
    return out


def standardise(z, groups):
    s = pd.Series(z).groupby(groups).transform("std").values
    return z / np.where(s > 0, s, 1)


def fit_logistic(X, y):
    def nll(beta):
        t = X @ beta
        return np.sum(np.logaddexp(0, t) - y * t)

    def grad(beta):
        return X.T @ (1 / (1 + np.exp(-(X @ beta))) - y)

    return minimize(nll, np.zeros(X.shape[1]), jac=grad, method="L-BFGS-B").x


def design(z, d, last):
    cols = [z, np.where(d.swap.values == 0, 1.0, -1.0)]  # margin, label-token bias (class a shown as "A")
    if last:
        cols.append(d.last_a.values)
    return np.column_stack(cols)


def order_weighted(cfg):
    rdir = out_dir(cfg)
    LA = json.load(open(rdir / "summary.json"))["layers_selected"]["ip"]["apriori"]
    tasks = load_tasks(cfg)
    tmap = {t["id"]: t for t in tasks}
    tr = load_trials(rdir)
    tr = tr[(tr.labelset == "AB") & (tr.tier != "control")].reset_index(drop=True)
    mg = tr.logp_correct - tr.logp_incorrect
    tr["chose_a"] = (np.where(tr.query_class == "a", mg, -mg) > 0).astype(float)
    b = cfg["behavior"]
    last = {}
    for m in tr.m.unique():
        for tid in tr.task_id.unique():
            for s in draw_support_sets(tmap[tid], int(m), b["n_support_sets"], b["queries_per_class"], cfg["seed"]):
                last[(tid, int(m), s.set_idx)] = s.support[-1][1]
    tr["last_a"] = [1.0 if last[(t, int(m), s)] == "a" else -1.0 for t, m, s in zip(tr.task_id, tr.m, tr.set_idx)]
    tr["matches_last"] = [last[(t, int(m), s)] == c for t, m, s, c in zip(tr.task_id, tr.m, tr.set_idx, tr.query_class)]
    rows, split = [], []
    cdir = out_dir(cfg, "cache")
    for m in sorted(tr.m.unique()):
        d = tr[tr.m == m].reset_index(drop=True)
        vec = load_rep(cdir, "ip", int(m), LA)
        feats = trial_features(cfg, int(m), d, tmap, vec)
        grp = d.task_id.values
        grid = [(0.0, 0.0)] + [g for g in itertools.product(GRID, GRID) if g != (0.0, 0.0)]
        if m == 1:  # one example per class: weights cannot change the prototypes
            grid = [(0.0, 0.0)]
        Z = {g: standardise(weighted_margin(feats, *g), grp) for g in grid}
        ok = np.isfinite(Z[(0.0, 0.0)])
        d, grp, y = d[ok].reset_index(drop=True), grp[ok], d.chose_a.values[ok]
        Z = {g: z[ok] for g, z in Z.items()}
        plain_agree = np.mean((Z[(0.0, 0.0)] > 0) == (y > 0.5))
        for name, (ordw, lst) in VARIANTS.items():
            if ordw and m == 1:
                continue
            pred = np.zeros(len(y))
            picked = []
            for tr_idx, te_idx in GroupKFold(5).split(y, y, grp):
                best = None
                for g in (grid if ordw else [(0.0, 0.0)]):
                    X = design(Z[g], d, lst)
                    beta = fit_logistic(X[tr_idx], y[tr_idx])
                    t = X[tr_idx] @ beta
                    ll = np.sum(np.logaddexp(0, t) - y[tr_idx] * t)
                    if best is None or ll < best[0]:
                        best = (ll, g, beta)
                _, g, beta = best
                picked.append((g, beta))
                pred[te_idx] = 1 / (1 + np.exp(-(design(Z[g], d, lst)[te_idx] @ beta)))
            pc = np.clip(pred, 1e-9, 1 - 1e-9)
            agree = (pred > 0.5) == (y > 0.5)
            p_med, r_med = np.median([g[0] for g, _ in picked]), np.median([g[1] for g, _ in picked])
            last_coef = float(np.median([bb[2] for _, bb in picked])) if lst else np.nan
            rows.append(dict(model=cfg["model_tag"], m=int(m), variant=name, n=len(y),
                             agreement=agree.mean(), logloss=-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)),
                             primacy=p_med, recency=r_med, last_label_coef=last_coef, plain_agreement_unfitted=plain_agree))
            qa = d.query_class.values == "a"
            pred_correct = np.where(qa, pred, 1 - pred)
            for ml in (False, True):
                s = d.matches_last.values == ml
                split.append(dict(model=cfg["model_tag"], m=int(m), variant=name, query_matches_last=ml,
                                  pred_acc=pred_correct[s].mean(), llm_acc=d.correct.values[s].mean()))
        print(cfg["model_tag"], "m", m, "done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(split)


def figure(O, S, path, split_model="qwen2.5-3b"):
    models = list(dict.fromkeys(O.model))
    cols = {"prototype": "#7f7f7f", "order-weighted prototype": "#ff7f0e", "prototype + last label": "#1f77b4",
            "order-weighted + last label": "#d62728"}
    fig, axes = plt.subplots(1, len(models) + 1, figsize=(4 * (len(models) + 1), 3.4))
    for ax, mo in zip(axes, models):
        o = O[O.model == mo]
        for v, c in cols.items():
            x = o[o.variant == v].sort_values("m")
            if v.startswith("order-weighted"):  # identical to the unweighted rule at m = 1
                base = "prototype" if v == "order-weighted prototype" else "prototype + last label"
                x = pd.concat([o[(o.variant == base) & (o.m == 1)], x])
            ax.plot(x.m, x.agreement, "-o", c=c, ms=4, lw=1.5, label=v)
        ax.set_title(mo, fontsize=10)
        ax.set_ylim(0.55, 1)
        ax.set_xlabel("examples per class (m)")
    axes[0].set_ylabel("held-out agreement with LLM choice")
    axes[0].legend(fontsize=7, loc="lower right")
    ax = axes[-1]
    s = S[S.model == split_model]
    for ml, ls in ((False, "-"), (True, "--")):
        tag = "same" if ml else "different"
        x = s[(s.variant == "prototype") & (s.query_matches_last == ml)].sort_values("m")
        ax.plot(x.m, x.llm_acc, ls, marker="s", ms=4, c="k", label=f"LLM, {tag}")
        ax.plot(x.m, x.pred_acc, ls, marker="o", ms=4, c=cols["prototype"], label=f"prototype, {tag}")
        x = pd.concat([s[(s.variant == "prototype + last label") & (s.m == 1) & (s.query_matches_last == ml)],
                       s[(s.variant == "order-weighted + last label") & (s.query_matches_last == ml)]]).sort_values("m")
        ax.plot(x.m, x.pred_acc, ls, marker="o", ms=4, c=cols["order-weighted + last label"],
                label=f"order-weighted + last label, {tag}")
    ax.set_title(f"{split_model}: answer same vs different class as last example", fontsize=8)
    ax.set_ylabel("accuracy")
    ax.set_xlabel("examples per class (m)")
    ax.legend(fontsize=6)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10])
        ax.set_xticklabels([1, 2, 5, 10])
        ax.minorticks_off()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    args = ap.parse_args()
    odir = Path("results/comparison")
    odir.mkdir(parents=True, exist_ok=True)
    A, O, S = [], [], []
    for c in args.configs:
        cfg = load_config(c)
        A.append(same_examples(cfg))
        o, s = order_weighted(cfg)
        O.append(o)
        S.append(s)
    A, O, S = pd.concat(A), pd.concat(O), pd.concat(S)
    A.to_csv(odir / "tf_same_examples.csv", index=False)
    O.to_csv(odir / "tf_order_weighted.csv", index=False)
    S.to_csv(odir / "tf_order_weighted_split.csv", index=False)
    figure(O, S, odir / "tf_order_weighted.png")
    pd.set_option("display.width", 200)
    print(A.round(3).to_string(index=False))
    print(O.round(3).to_string(index=False))
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
