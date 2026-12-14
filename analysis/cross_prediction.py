"""Is it the LLM's *own* geometry that predicts its behavior?

Sources of theory predictions: each LLM's in-prompt (ip) and context-free (cf) geometry at its a-priori layer L*,
and an external sentence-embedding model (all-MiniLM-L6-v2; extraction/external_embeddings.py).
Targets: each LLM's A/B accuracy. If own-model geometry were special, the diagonal (source = target) would beat
off-diagonal sources.

Outputs: results/comparison/cross_prediction.csv, cross_prediction.png
Run: python -m analysis.cross_prediction --configs config/qwen2.5-1.5b.yaml config/qwen2.5-3b.yaml config/qwen2.5-7b.yaml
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

from analysis.compute_geometry import task_rows
from analysis.stats import boot_corr, corr, within_group_corr
from extraction.model_utils import load_config, load_tasks, out_dir

OUT = Path("results/comparison")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sources, targets = {}, {}
    tasks = None
    for c in args.configs:
        cfg = load_config(c)
        rdir = out_dir(cfg)
        if not (rdir / "summary.json").exists():
            continue
        tasks = load_tasks(cfg)
        S = json.load(open(rdir / "summary.json"))
        M = pd.read_parquet(rdir / "tables" / "merged.parquet")
        tag = cfg["model_tag"]
        for rep in ("ip", "cf"):
            L = S["layers_selected"][rep]["apriori"]
            x = M[(M.rep == rep) & (M.layer == L)]
            sources[f"{tag} {rep} L{L}"] = x.set_index(["task_id", "m"]).theory_acc
        x = M[(M.rep == "ip")].drop_duplicates(["task_id", "m"])
        targets[tag] = x.set_index(["task_id", "m"])[["llm_acc", "tier"]]
    # external embedding source
    rows = task_rows(("cache/minilm", "cf", None, 0, tasks, 0, False))
    E = pd.DataFrame(rows)
    E["theory_acc"] = 1 - E["th_unbiased_si34_err"]
    sources["MiniLM-L6 (external) cf"] = E.set_index(["task_id", "m"]).theory_acc
    # also: the simplest model-free predictor, normalised centroid distance in MiniLM
    sources["MiniLM-L6 normalised centroid dist"] = E.set_index(["task_id", "m"]).norm_dist

    out = []
    for sname, s in sources.items():
        for tname, t in targets.items():
            j = t.join(s.rename("pred"), how="inner")
            for m, x in j.groupby(level="m"):
                nc = x[x.tier != "control"]
                r, lo, hi = boot_corr(nc.pred, nc.llm_acc, "spearman")
                out.append(dict(source=sname, target=tname, m=m, rho_all=corr(x.pred, x.llm_acc, "spearman"),
                                rho_noncontrol=r, lo=lo, hi=hi,
                                rho_within_tier=within_group_corr(x.pred, x.llm_acc, x.tier, "spearman")))
    R = pd.DataFrame(out)
    R.to_csv(OUT / "cross_prediction.csv", index=False)
    # paired bootstrap: own in-prompt geometry vs external MiniLM geometry, per target model and m
    from analysis.stats import boot_corr_diff

    tests = []
    for tname, t in targets.items():
        own = [k for k in sources if k.startswith(f"{tname} ip")][0]
        j = t.join(sources[own].rename("own")).join(sources["MiniLM-L6 (external) cf"].rename("ext"))
        for m, x in j.groupby(level="m"):
            nc = x[x.tier != "control"]
            d, lo, hi, p = boot_corr_diff(nc.own, nc.ext, nc.llm_acc, "spearman")
            tests.append(dict(target=tname, m=m, own=own, rho_diff_own_minus_minilm=d, lo=lo, hi=hi, p=p))
    pd.DataFrame(tests).to_csv(OUT / "own_vs_external_tests.csv", index=False)
    print(pd.DataFrame(tests).round(3).to_string())
    ms = sorted(R.m.unique())
    fig, axes = plt.subplots(2, len(ms), figsize=(4.6 * len(ms), 9), squeeze=False)
    for i, field in enumerate(("rho_noncontrol", "rho_within_tier")):
        for j, m in enumerate(ms):
            ax = axes[i, j]
            P = R[R.m == m].pivot(index="source", columns="target", values=field)
            P = P.reindex(list(sources))
            im = ax.imshow(P.values, vmin=0, vmax=1, cmap="viridis")
            for a in range(P.shape[0]):
                for b in range(P.shape[1]):
                    ax.text(b, a, f"{P.values[a, b]:.2f}", ha="center", va="center", fontsize=7,
                            color="w" if P.values[a, b] < 0.6 else "k")
            ax.set_xticks(range(P.shape[1]))
            ax.set_xticklabels(P.columns, rotation=30, fontsize=7)
            ax.set_yticks(range(P.shape[0]))
            ax.set_yticklabels(P.index if j == 0 else [], fontsize=7)
            ax.set_title(f"m={m}: {'non-control ρ' if field == 'rho_noncontrol' else 'within-tier ρ'}", fontsize=9)
    fig.suptitle("Theory-predicted accuracy from source geometry (rows) vs LLM accuracy of target model (columns)")
    fig.tight_layout()
    fig.savefig(OUT / "cross_prediction.png", dpi=140)
    plt.close(fig)
    print(R.pivot_table(index="source", columns=["target", "m"], values="rho_noncontrol").round(2).to_string())


if __name__ == "__main__":
    main()
