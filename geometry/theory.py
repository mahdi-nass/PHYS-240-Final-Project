"""Geometric theory of few-shot prototype learning (Sorscher, Ganguli & Sompolinsky, PNAS 2022).

See theory.md for the equations and symbol definitions. All geometric quantities are computed from
P x N point clouds via P x P Gram matrices so that N (the LLM hidden size) can be large.

SNR variants:
  'eq1'  : main-text Eq. 1 (dominant terms only)
  'si34' : full SI expression, Eq. SI.34 (D_tot = inf, i.e. Gaussian manifolds, unless d_tot is given)

Geometry estimators:
  'plugin'   : the paper's estimator: empirical centroid / covariance (normalised by P) of the point cloud.
  'unbiased' : unbiased estimates of the *population* geometry from P i.i.d. samples (our addition; see
               theory.md section 3d). Needed when P is small (P ~ 30-60 words): the plug-in participation
               ratio is biased towards P and the plug-in signal is biased upwards.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.special import erfc

VARIANTS = ("eq1", "si34")
ESTIMATORS = ("plugin", "unbiased")


def H(x):
    """Gaussian tail function H(x) = int_x^inf e^{-t^2/2}/sqrt(2 pi) dt."""
    return 0.5 * erfc(np.asarray(x, dtype=np.float64) / np.sqrt(2.0))


@dataclass
class Manifold:
    """Summary statistics of one concept manifold (point cloud X, shape P x N)."""

    centroid: np.ndarray  # (N,)
    Xc: np.ndarray  # (P, N) centred points
    P: int
    N: int
    G: np.ndarray  # (P, P) Gram matrix of centred points

    @classmethod
    def from_points(cls, X: np.ndarray) -> "Manifold":
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 4:
            raise ValueError(f"need a (P>=4, N) point cloud, got {X.shape}")
        c = X.mean(0)
        Xc = X - c
        return cls(centroid=c, Xc=Xc, P=X.shape[0], N=X.shape[1], G=Xc @ Xc.T)

    # --- plug-in (paper) estimates: covariance normalised by P -------------------------------
    def trC(self, estimator="plugin") -> float:
        """R^2 = tr C (total variance)."""
        d = self.P if estimator == "plugin" else self.P - 1
        return float(np.trace(self.G) / d)

    def trC2(self, estimator="plugin") -> float:
        """tr C^2."""
        if estimator == "plugin":
            return float(np.sum(self.G * self.G) / self.P**2)
        # Srivastava (2005) normal-theory unbiased estimator of tr(Sigma^2), n = P - 1 d.o.f.
        n = self.P - 1
        trS = np.trace(self.G) / n
        trS2 = np.sum(self.G * self.G) / n**2
        est = n**2 / ((n - 1) * (n + 2)) * (trS2 - trS**2 / n)
        # tr(Sigma^2) >= (tr Sigma)^2 / min(N, ...) ; guard against negative/degenerate estimates
        return float(max(est, trS**2 / self.N))

    def D(self, estimator="plugin") -> float:
        """Participation-ratio dimension (tr C)^2 / tr C^2."""
        return self.trC(estimator) ** 2 / self.trC2(estimator)

    def quad(self, v: np.ndarray, estimator="plugin") -> float:
        """v^T C v."""
        p = self.Xc @ v
        d = self.P if estimator == "plugin" else self.P - 1
        return float(p @ p / d)


@dataclass
class PairGeometry:
    """Dimensionless geometry of manifold a (test) relative to manifold b (training competitor)."""

    signal: float  # ||Delta x0||^2 = ||x0a - x0b||^2 / R_a^2
    R2_ratio: float  # R_b^2 / R_a^2   (bias term is R2_ratio - 1)
    Da: float
    Db: float
    sn_a: float  # ||Delta x0 . U_a||^2 = Delta^T C_a Delta / (tr C_a)^2
    sn_b: float  # ||Delta x0 . U_b||^2 = Delta^T C_b Delta / (tr C_a)^2
    nn: float  # ||U_a^T U_b||_F^2 = tr(C_a C_b) / (tr C_a)^2
    Pa: int
    Pb: int
    # raw quantities, useful for baselines
    dist2: float  # ||x0a - x0b||^2 (estimator-dependent)
    R2a: float
    R2b: float
    cos_centroid: float  # cosine similarity of the two (empirical) centroids

    @property
    def bias(self) -> float:
        return self.R2_ratio - 1.0

    @property
    def csa(self) -> float:
        """Signal-noise overlap of manifold a as a fraction of its variance (code variable `csa`)."""
        return self.sn_a / self.signal if self.signal > 0 else np.nan

    def as_dict(self) -> dict:
        d = asdict(self)
        d["bias"] = self.bias
        return d


def pair_geometry(Ma: Manifold, Mb: Manifold, estimator: str = "plugin") -> PairGeometry:
    if estimator not in ESTIMATORS:
        raise ValueError(estimator)
    delta = Ma.centroid - Mb.centroid
    cross = Ma.Xc @ Mb.Xc.T  # P_a x P_b
    R2a, R2b = Ma.trC(estimator), Mb.trC(estimator)
    trCa2, trCb2 = Ma.trC2(estimator), Mb.trC2(estimator)
    da, db = (Ma.P, Mb.P) if estimator == "plugin" else (Ma.P - 1, Mb.P - 1)
    trCaCb = float(np.sum(cross * cross)) / (da * db)  # unbiased for independent samples
    dist2 = float(delta @ delta)
    qa, qb = Ma.quad(delta, estimator), Mb.quad(delta, estimator)
    if estimator == "unbiased":
        # E||xbar_a - xbar_b||^2 = ||Delta||^2 + tr Ca/Pa + tr Cb/Pb
        dist2 = dist2 - R2a / Ma.P - R2b / Mb.P
        # E[dhat^T S_a dhat] = Delta^T Ca Delta + tr(Ca^2)/Pa + tr(Ca Cb)/Pb  (normal theory)
        # (not clipped at 0: clipping biases the estimate; the total variance is floored in snr())
        qa = qa - trCa2 / Ma.P - trCaCb / Mb.P
        qb = qb - trCaCb / Ma.P - trCb2 / Mb.P
    na, nb = np.linalg.norm(Ma.centroid), np.linalg.norm(Mb.centroid)
    return PairGeometry(
        signal=dist2 / R2a,
        R2_ratio=R2b / R2a,
        Da=R2a**2 / trCa2,
        Db=R2b**2 / trCb2,
        sn_a=qa / R2a**2,
        sn_b=qb / R2a**2,
        nn=trCaCb / R2a**2,
        Pa=Ma.P,
        Pb=Mb.P,
        dist2=dist2,
        R2a=R2a,
        R2b=R2b,
        cos_centroid=float(Ma.centroid @ Mb.centroid / (na * nb)),
    )


def snr_terms(g, m: int, variant: str = "eq1", d_tot: float = np.inf):
    """Return (mu, sigma^2) of the normalised field h/R_a^2 for test examples of manifold a.

    SNR_a = mu / sqrt(sigma^2), error eps_a = H(SNR_a).
    """
    if variant == "eq1":
        # Eq. 1: SNR = 1/2 (signal + bias/m) / sqrt(D_a^-1/m + sn_b/m + sn_a)
        mu = 0.5 * (g.signal + g.bias / m)
        var = 1.0 / (g.Da * m) + g.sn_b / m + g.sn_a
        return mu, var
    if variant == "si34":
        mu = 0.5 * g.signal + 0.5 * g.bias / m
        fa = 1.0 - g.Da / (m * d_tot)
        fb = 1.0 - g.Db / (m * d_tot)
        var = (
            1.0 / (g.Da * m)
            + fa / (2 * g.Da * m**2)
            + fb * g.R2_ratio**2 / (2 * g.Db * m**2)
            + g.sn_a
            + g.sn_b / m
            + g.nn / m
        )
        return mu, var
    raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")


def snr(g, m: int, variant: str = "eq1", d_tot: float = np.inf) -> float:
    mu, var = snr_terms(g, m, variant, d_tot)
    # floor: the variance can never be below the dimension term alone (all other terms are >= 0 in
    # the population; unbiased estimates of them can be slightly negative)
    var = max(var, 1.0 / (g.Da * m))
    return float(mu / np.sqrt(var))


def term_breakdown(g: PairGeometry, m: int) -> dict:
    """Interpretable SI.34 terms for manifold a (for plotting each quantity vs behavior)."""
    return dict(
        signal=g.signal,
        bias_term=g.bias / m,
        dim_term=1.0 / (g.Da * m),
        sn_overlap_term=g.sn_a + g.sn_b / m,
        nn_term=g.nn / m,
    )


def task_theory(Xa: np.ndarray, Xb: np.ndarray, ms=(1, 2, 5, 10), variants=VARIANTS,
                estimators=ESTIMATORS) -> dict:
    """Theory predictions for a binary task (a vs b) from raw point clouds.

    Returns {'geom': {est: (g_ab, g_ba)}, 'pred': {(est, variant, m): dict(snr_a, snr_b, err_a, err_b, err)}}
    """
    Ma, Mb = Manifold.from_points(Xa), Manifold.from_points(Xb)
    out = {"geom": {}, "pred": {}}
    for est in estimators:
        gab, gba = pair_geometry(Ma, Mb, est), pair_geometry(Mb, Ma, est)
        out["geom"][est] = (gab, gba)
        for v in variants:
            for m in ms:
                sa, sb = snr(gab, m, v), snr(gba, m, v)
                ea, eb = float(H(sa)), float(H(sb))
                out["pred"][(est, v, m)] = dict(snr_a=sa, snr_b=sb, err_a=ea, err_b=eb, err=(ea + eb) / 2)
    return out


def pair_geometry_gaussian(x0a, Aa, x0b, Ab) -> PairGeometry:
    """Exact population geometry for Gaussian manifolds x = x0 + A z, z ~ N(0, I) (C = A A^T)."""
    delta = np.asarray(x0a, float) - np.asarray(x0b, float)
    Ga, Gb = Aa.T @ Aa, Ab.T @ Ab  # K x K; tr C = tr(A^T A), tr C^2 = ||A^T A||_F^2
    R2a, R2b = np.trace(Ga), np.trace(Gb)
    trCa2, trCb2 = np.sum(Ga * Ga), np.sum(Gb * Gb)
    cross = Aa.T @ Ab
    trCaCb = np.sum(cross * cross)
    qa, qb = np.sum((Aa.T @ delta) ** 2), np.sum((Ab.T @ delta) ** 2)
    na, nb = np.linalg.norm(x0a), np.linalg.norm(x0b)
    return PairGeometry(signal=delta @ delta / R2a, R2_ratio=R2b / R2a, Da=R2a**2 / trCa2, Db=R2b**2 / trCb2,
                        sn_a=qa / R2a**2, sn_b=qb / R2a**2, nn=trCaCb / R2a**2, Pa=10**9, Pb=10**9,
                        dist2=float(delta @ delta), R2a=R2a, R2b=R2b,
                        cos_centroid=float(x0a @ x0b / (na * nb)) if na * nb > 0 else np.nan)
