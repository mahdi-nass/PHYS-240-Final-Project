"""Monte-Carlo m-shot prototype learner on fixed point clouds.

Episodes draw m support points per class WITHOUT replacement; every remaining point of each class is
used as a query (equivalent in expectation to drawing a single held-out query, as in the LLM task).
All distances are computed from Gram matrices, so the cost is independent of the ambient dimension N.
"""
from __future__ import annotations

import numpy as np


def _gram(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    return np.asarray(X, np.float64) @ np.asarray(Y, np.float64).T


def prototype_error(Xa, Xb, m: int, n_episodes: int = 2000, rng=None, return_episodes: bool = False):
    """Empirical m-shot prototype-learning error on manifolds a and b.

    Returns (err_a, err_b): mean error over episodes on queries of class a / class b.
    Ties (equal distance) count as half an error.
    """
    rng = np.random.default_rng(rng)
    Xa = np.asarray(Xa, np.float64)
    Xb = np.asarray(Xb, np.float64)
    # centre jointly for numerical stability (distances are translation invariant)
    mu = 0.5 * (Xa.mean(0) + Xb.mean(0))
    Xa, Xb = Xa - mu, Xb - mu
    Pa, Pb = len(Xa), len(Xb)
    if m >= Pa or m >= Pb:
        raise ValueError(f"m={m} must be < P (Pa={Pa}, Pb={Pb})")
    Gaa, Gbb, Gab = _gram(Xa, Xa), _gram(Xb, Xb), _gram(Xa, Xb)

    # support index sets, shape (E, m), without replacement within each episode
    Sa = np.argsort(rng.random((n_episodes, Pa)), axis=1)[:, :m]
    Sb = np.argsort(rng.random((n_episodes, Pb)), axis=1)[:, :m]

    # ||p||^2 for each prototype: mean over support pairs of the Gram
    pa2 = Gaa[Sa[:, :, None], Sa[:, None, :]].mean((1, 2))  # (E,)
    pb2 = Gbb[Sb[:, :, None], Sb[:, None, :]].mean((1, 2))
    # x . p for every point x and episode: (E, P)
    xa_pa = Gaa[:, Sa].mean(-1).T  # Gaa[:, Sa] -> (Pa, E, m)
    xa_pb = Gab[:, Sb].mean(-1).T
    xb_pb = Gbb[:, Sb].mean(-1).T
    xb_pa = Gab.T[:, Sa].mean(-1).T
    # h = 1/2||x - p_other||^2 - 1/2||x - p_own||^2  (the ||x||^2 cancels)
    ha = (-xa_pb + 0.5 * pb2[:, None]) - (-xa_pa + 0.5 * pa2[:, None])
    hb = (-xb_pa + 0.5 * pa2[:, None]) - (-xb_pb + 0.5 * pb2[:, None])
    erra_pt = (ha < 0) + 0.5 * (ha == 0)
    errb_pt = (hb < 0) + 0.5 * (hb == 0)
    # exclude support points from the query set
    mask_a = np.ones((n_episodes, Pa), bool)
    np.put_along_axis(mask_a, Sa, False, axis=1)
    mask_b = np.ones((n_episodes, Pb), bool)
    np.put_along_axis(mask_b, Sb, False, axis=1)
    ea = (erra_pt * mask_a).sum(1) / mask_a.sum(1)
    eb = (errb_pt * mask_b).sum(1) / mask_b.sum(1)
    if return_episodes:
        return ea, eb
    return float(ea.mean()), float(eb.mean())


def prototype_error_gaussian(x0a, Ca_sqrt, x0b, Cb_sqrt, m: int, n_episodes: int = 20000, rng=None,
                             batch: int = 2000):
    """Prototype error for (infinite) Gaussian manifolds x = x0 + A z, z ~ N(0, I).

    Ca_sqrt / Cb_sqrt are N x K factor matrices (C = A A^T). One query per class per episode.
    """
    rng = np.random.default_rng(rng)
    N, Ka = Ca_sqrt.shape
    Kb = Cb_sqrt.shape[1]
    errs_a, errs_b = [], []
    done = 0
    while done < n_episodes:
        E = min(batch, n_episodes - done)
        za = rng.standard_normal((E, m + 1, Ka))
        zb = rng.standard_normal((E, m + 1, Kb))
        xa = x0a + za @ Ca_sqrt.T  # (E, m+1, N)
        xb = x0b + zb @ Cb_sqrt.T
        pa, pb = xa[:, :m].mean(1), xb[:, :m].mean(1)
        qa, qb = xa[:, m], xb[:, m]
        errs_a.append(((qa - pa) ** 2).sum(-1) >= ((qa - pb) ** 2).sum(-1))
        errs_b.append(((qb - pb) ** 2).sum(-1) >= ((qb - pa) ** 2).sum(-1))
        done += E
    return float(np.concatenate(errs_a).mean()), float(np.concatenate(errs_b).mean())
