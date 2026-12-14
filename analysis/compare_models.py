"""Cross-model summary figures/tables (run after analysis.analyze for each model).

Outputs: results/comparison/{corr_vs_depth.png, corr_vs_depth_withintier.png, acc_vs_m_models.png,
         headline_table.csv, headline_table.md}
Run: python -m analysis.compare_models --configs config/qwen2.5-1.5b.yaml config/qwen2.5-3b.yaml config/qwen2.5-7b.yaml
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

from extraction.model_utils import load_config, out_dir

OUT = Path("results/comparison")
COLS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
TIERS = ["easy", "medium", "hard", "control"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    models = []
    for c in args.configs:
        cfg = load_config(c)
        rdir = out_dir(cfg)
        if not (rdir / "summary.json").exists():
            print(f"skip {c}: no summary")
            continue
        C = pd.read_csv(rdir / "tables" / "correlations.csv")
        S = json.load(open(rdir / "summary.json"))
        B = pd.read_csv(rdir / "tables" / "behavior_by_tier.csv")
        M = pd.read_parquet(rdir / "tables" / "merged.parquet")
        nL = C.layer.max()
        models.append(dict(tag=cfg["model_tag"], C=C, S=S, B=B, M=M, nL=nL))

    preds = [("theory (SI.34, unbiased)", "-"), ("in-context prototype", "-."), ("linear probe acc", ":"),
             ("centroid cosine dist (centred)", "--")]
    for field, fname in (("r", "corr_vs_depth.png"), ("within_tier", "corr_vs_depth_withintier.png")):
        ms = sorted(models[0]["C"].m.unique())
        fig, axes = plt.subplots(len(preds), len(ms), figsize=(4.2 * len(ms), 3.0 * len(preds)), sharey="row",
                                 squeeze=False)
        for i, (pname, ls) in enumerate(preds):
            for j, m in enumerate(ms):
                ax = axes[i, j]
                for k, md in enumerate(models):
                    c = md["C"]
                    c = c[(c.rep == "ip") & (c.m == m) & (c.method == "spearman") & (c.subset == "all") &
                          (c.predictor == pname)].sort_values("layer")
                    ax.plot(c.layer / md["nL"], c[field], ls, c=COLS[k], label=md["tag"])
                ax.axhline(0, c="k", lw=0.5)
                ax.set_title(f"{pname}, m={m}", fontsize=8)
                if j == 0:
                    ax.set_ylabel("Spearman ρ" if field == "r" else "within-tier ρ")
                if i == len(preds) - 1:
                    ax.set_xlabel("relative depth (layer / #layers)")
        axes[0, 0].legend(fontsize=7)
        fig.suptitle(f"In-prompt representations: correlation with LLM accuracy across models "
                     f"({'all tasks' if field == 'r' else 'within tier'})")
        fig.tight_layout()
        fig.savefig(OUT / fname, dpi=140)
        plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    for ax, tier in zip(axes, TIERS):
        for k, md in enumerate(models):
            b = md["B"]
            for ls_, lab in (("AB", "-"), ("foobar", ":")):
                s = b[(b.labelset == ls_) & (b.tier == tier)].sort_values("m")
                ax.plot(s.m, s.acc, lab, marker="o", c=COLS[k], label=f"{md['tag']} {ls_}")
            x = md["M"]
            L = md["S"]["layers_selected"]["ip"]["apriori"]
            s = x[(x.rep == "ip") & (x.layer == L) & (x.tier == tier)].groupby("m").theory_acc.mean()
            ax.plot(s.index, s.values, "--", c=COLS[k], alpha=0.6, lw=1)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10])
        ax.set_xticklabels([1, 2, 5, 10])
        ax.axhline(0.5, c="k", lw=0.5)
        ax.set_title(tier)
        ax.set_xlabel("m")
    axes[0].set_ylabel("accuracy")
    axes[0].legend(fontsize=6)
    fig.suptitle("LLM accuracy vs shots (solid A/B, dotted foo/bar); dashed = theory at each model's L*")
    fig.tight_layout()
    fig.savefig(OUT / "acc_vs_m_models.png", dpi=140)
    plt.close(fig)

    rows = []
    for md in models:
        C, S = md["C"], md["S"]
        for rep in ("ip", "cf"):
            L = S["layers_selected"][rep]["apriori"]
            for m in sorted(C.m.unique()):
                c = C[(C.rep == rep) & (C.layer == L) & (C.m == m) & (C.method == "spearman")]
                for pname in ["theory (SI.34, unbiased)", "theory (Eq.1, plug-in)", "simulated prototype",
                              "in-context prototype", "linear probe acc", "normalised centroid dist",
                              "centroid cosine dist (centred)", "centroid cosine dist (raw)", "theory vs sim (validation)"]:
                    a = c[(c.predictor == pname) & (c.subset == "all")]
                    n = c[(c.predictor == pname) & (c.subset == "noncontrol")]
                    if a.empty:
                        continue
                    rows.append(dict(model=md["tag"], rep=rep, layer=L, m=m, predictor=pname,
                                     rho_all=a.r.iloc[0], lo=a.lo.iloc[0], hi=a.hi.iloc[0],
                                     rho_noncontrol=n.r.iloc[0], rho_within_tier=a.within_tier.iloc[0]))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "headline_table.csv", index=False)
    with open(OUT / "headline_table.md", "w") as f:
        for (model, rep), t in T.groupby(["model", "rep"], sort=False):
            f.write(f"\n### {model} — {'in-prompt' if rep == 'ip' else 'context-free'} (layer {t.layer.iloc[0]})\n\n")
            p = t.pivot_table(index="predictor", columns="m", values=["rho_all", "rho_within_tier"])
            f.write(p.round(2).to_markdown() + "\n")
    print(open(OUT / "headline_table.md").read())


if __name__ == "__main__":
    main()
