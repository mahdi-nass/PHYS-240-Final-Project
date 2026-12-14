"""Per (representation, layer, task, m): theory predictions, simulated prototype error, geometry, baselines.

Representations
  cf     : context-free word vectors (mean over neutral templates); same manifold for every m
  ip     : in-prompt word vectors = mean hidden state of the word over all few-shot prompts with the same m
           (words that never occurred in a prompt with that m are dropped from that manifold)
(The per-trial in-context prototype learner, which uses the actual states of each prompt, is computed from the
 trials in analysis/analyze.py.)

Output: results/<tag>/geometry.parquet
Run:    python -m analysis.compute_geometry --config config/qwen2.5-1.5b.yaml
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from extraction.model_utils import load_config, load_tasks, out_dir
from geometry.prototype import prototype_error
from geometry.theory import H, Manifold, pair_geometry, snr

MS = (1, 2, 5, 10)
N_EPISODES = 1000
PROBE_EVERY = 1  # compute the linear probe at every k-th layer


def load_rep(cdir: Path, rep: str, m: int | None, layer: int):
    sub = cdir / ("context_free" if rep == "cf" else f"in_prompt/m{m}")
    words = json.load(open(sub / "words.json"))
    X = np.load(sub / f"layer_{layer}.npy").astype(np.float64)
    keep = np.ones(len(words), bool)
    if rep == "ip":
        keep = np.load(sub / "counts.npy") > 0
    return {w: X[i] for i, w in enumerate(words) if keep[i]}


def probe_acc(Xa, Xb, seed=0):
    X = np.vstack([Xa, Xb])
    y = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return float(cross_val_score(clf, X, y, cv=cv).mean())


def task_rows(args):
    """All rows for one (rep, layer, m_manifold) and every task."""
    cdir, rep, m_man, layer, tasks, seed, do_probe = args
    vec = load_rep(Path(cdir), rep, m_man, layer)
    allX = np.stack(list(vec.values()))
    gmean = allX.mean(0)
    rows = []
    ms = MS if rep == "cf" else (m_man,)
    for t in tasks:
        wa = [w for w in t["words_a"] if w in vec]
        wb = [w for w in t["words_b"] if w in vec]
        if min(len(wa), len(wb)) < 12:
            continue
        Xa, Xb = np.stack([vec[w] for w in wa]), np.stack([vec[w] for w in wb])
        Ma, Mb = Manifold.from_points(Xa), Manifold.from_points(Xb)
        geo = {e: (pair_geometry(Ma, Mb, e), pair_geometry(Mb, Ma, e)) for e in ("plugin", "unbiased")}
        ca, cb = Ma.centroid - gmean, Mb.centroid - gmean
        base = dict(
            rep=rep, layer=layer, task_id=t["id"], tier=t["tier"], kind=t["kind"], Pa=len(wa), Pb=len(wb),
            cos_dist_raw=1 - geo["plugin"][0].cos_centroid,
            cos_dist_centered=float(1 - ca @ cb / (np.linalg.norm(ca) * np.linalg.norm(cb))),
            norm_dist=float(geo["plugin"][0].dist2 / (0.5 * (Ma.trC() + Mb.trC()))),
            probe_acc=probe_acc(Xa, Xb, seed) if do_probe else np.nan,
        )
        for e, (gab, gba) in geo.items():
            for side, g in (("a", gab), ("b", gba)):
                base.update({f"{e}_{side}_{k}": getattr(g, k) for k in ("signal", "bias", "Da", "sn_a", "sn_b", "nn")})
        for m in ms:
            if m >= min(len(wa), len(wb)) - 1:
                continue
            r = dict(base, m=m)
            for e, (gab, gba) in geo.items():
                for v in ("eq1", "si34"):
                    sa, sb = snr(gab, m, v), snr(gba, m, v)
                    r[f"th_{e}_{v}_err_a"], r[f"th_{e}_{v}_err_b"] = float(H(sa)), float(H(sb))
                    r[f"th_{e}_{v}_err"] = 0.5 * (float(H(sa)) + float(H(sb)))
                    r[f"th_{e}_{v}_snr"] = 0.5 * (sa + sb)
            ea, eb = prototype_error(Xa, Xb, m, N_EPISODES, rng=[seed, layer, m, int(t["id"][1:])])
            r.update(sim_err_a=ea, sim_err_b=eb, sim_err=0.5 * (ea + eb))
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    cfg = load_config(ap.parse_args().config)
    tasks = load_tasks(cfg)
    cdir = out_dir(cfg, "cache")
    rdir = out_dir(cfg)
    layers = json.load(open(rdir / "behavior" / "layers.json"))
    ms = cfg["behavior"]["ms"]
    jobs = []
    for li, L in enumerate(layers):
        do_probe = li % PROBE_EVERY == 0
        jobs.append((str(cdir), "cf", None, L, tasks, cfg["seed"], do_probe))
        for m in ms:
            jobs.append((str(cdir), "ip", m, L, tasks, cfg["seed"], do_probe))
    rows = []
    with ProcessPoolExecutor(ap.parse_args().workers) as ex:
        for i, r in enumerate(ex.map(task_rows, jobs)):
            rows += r
            if i % 20 == 0:
                print(f"{i + 1}/{len(jobs)} jobs", flush=True)
    df = pd.DataFrame(rows)
    df = df[df.m.isin(ms)]
    df.to_parquet(rdir / "geometry.parquet")
    print(f"saved {len(df)} rows -> {rdir / 'geometry.parquet'}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    main()
