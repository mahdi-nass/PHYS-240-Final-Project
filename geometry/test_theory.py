"""Unit tests for geometry/theory.py and geometry/prototype.py.  Run: pytest geometry -q"""
import numpy as np
import pytest

from geometry.theory import H, Manifold, pair_geometry, snr, snr_terms, task_theory
from geometry.prototype import prototype_error, prototype_error_gaussian


def test_H():
    assert H(0.0) == pytest.approx(0.5)
    assert H(1.0) == pytest.approx(0.158655, abs=1e-6)
    assert H(-1.0) == pytest.approx(1 - 0.158655, abs=1e-6)


def test_isotropic_geometry():
    rng = np.random.default_rng(0)
    N, D, P = 400, 40, 20000
    U = np.linalg.qr(rng.standard_normal((N, D)))[0]
    X = rng.standard_normal((P, D)) @ U.T * 0.5 + 3.0  # each axis variance 0.25
    M = Manifold.from_points(X)
    assert M.trC() == pytest.approx(D * 0.25, rel=0.02)
    assert M.D() == pytest.approx(D, rel=0.03)


def test_gram_equals_direct():
    rng = np.random.default_rng(1)
    Xa, Xb = rng.standard_normal((30, 50)), rng.standard_normal((25, 50)) + 1
    Ma, Mb = Manifold.from_points(Xa), Manifold.from_points(Xb)
    Ca, Cb = np.cov(Xa.T, bias=True), np.cov(Xb.T, bias=True)
    g = pair_geometry(Ma, Mb)
    d = Xa.mean(0) - Xb.mean(0)
    assert Ma.trC() == pytest.approx(np.trace(Ca))
    assert Ma.D() == pytest.approx(np.trace(Ca) ** 2 / np.trace(Ca @ Ca))
    assert g.sn_a == pytest.approx(d @ Ca @ d / np.trace(Ca) ** 2)
    assert g.sn_b == pytest.approx(d @ Cb @ d / np.trace(Ca) ** 2)
    assert g.nn == pytest.approx(np.trace(Ca @ Cb) / np.trace(Ca) ** 2)
    assert g.signal == pytest.approx(d @ d / np.trace(Ca))
    assert g.bias == pytest.approx(np.trace(Cb) / np.trace(Ca) - 1)


def _gaussian_pair(rng, N=60, Ka=20, Kb=15, sep=1.0, overlap=0.5):
    Aa = rng.standard_normal((N, Ka)) * rng.uniform(0.2, 1.0, Ka) / np.sqrt(Ka)
    Ab = rng.standard_normal((N, Kb)) * rng.uniform(0.2, 1.3, Kb) / np.sqrt(Kb)
    d = rng.standard_normal(N)
    d = sep * d / np.linalg.norm(d) + overlap * Aa[:, 0]
    return np.zeros(N), Aa, d, Ab


@pytest.mark.parametrize("m", [1, 3])
def test_si34_moments_exact_for_gaussians(m):
    """For Gaussian manifolds, mean and variance of h/R_a^2 must match SI.34 (D_tot=inf)."""
    rng = np.random.default_rng(2)
    x0a, Aa, x0b, Ab = _gaussian_pair(rng)
    Ca, Cb = Aa @ Aa.T, Ab @ Ab.T
    # geometry from the exact covariances (build big samples whose covariance equals C exactly)
    E = 400000
    za = rng.standard_normal((E, m + 1, Aa.shape[1]))
    zb = rng.standard_normal((E, m, Ab.shape[1]))
    xa = x0a + za @ Aa.T
    xb = x0b + zb @ Ab.T
    q, pa, pb = xa[:, m], xa[:, :m].mean(1), xb.mean(1)
    h = 0.5 * ((q - pb) ** 2).sum(-1) - 0.5 * ((q - pa) ** 2).sum(-1)
    R2a = np.trace(Ca)
    d = x0a - x0b

    class G:  # exact population geometry
        signal = d @ d / R2a
        R2_ratio = np.trace(Cb) / R2a
        bias = R2_ratio - 1
        Da = R2a**2 / np.trace(Ca @ Ca)
        Db = np.trace(Cb) ** 2 / np.trace(Cb @ Cb)
        sn_a = d @ Ca @ d / R2a**2
        sn_b = d @ Cb @ d / R2a**2
        nn = np.trace(Ca @ Cb) / R2a**2

    mu, var = snr_terms(G, m, "si34")
    assert (h / R2a).mean() == pytest.approx(mu, rel=0.01, abs=2e-3)
    assert (h / R2a).var() == pytest.approx(var, rel=0.02)


def _pop(rng, N=200, D=60):
    lam = 1.0 / np.arange(1, D + 1) ** 0.5
    U = np.linalg.qr(rng.standard_normal((N, D)))[0]
    return U * np.sqrt(lam)  # factor A, C = A A^T


def test_unbiased_estimators():
    """Averaged over many P=30 samples, the unbiased estimators recover the population geometry,
    while the plug-in participation ratio is strongly biased downwards (towards P)."""
    rng = np.random.default_rng(3)
    N = 200
    Aa, Ab = _pop(rng, N), _pop(rng, N)
    d = rng.standard_normal(N)
    d = 0.8 * d / np.linalg.norm(d) + 0.3 * Aa[:, 0]
    Ca, Cb = Aa @ Aa.T, Ab @ Ab.T
    true = dict(signal=d @ d / np.trace(Ca), Da=np.trace(Ca) ** 2 / np.trace(Ca @ Ca),
                sn_a=d @ Ca @ d / np.trace(Ca) ** 2, nn=np.trace(Ca @ Cb) / np.trace(Ca) ** 2)
    est = {"plugin": [], "unbiased": []}
    for _ in range(1500):
        Xa = rng.standard_normal((30, Aa.shape[1])) @ Aa.T
        Xb = d + rng.standard_normal((30, Ab.shape[1])) @ Ab.T
        Ma, Mb = Manifold.from_points(Xa), Manifold.from_points(Xb)
        for e in est:
            g = pair_geometry(Ma, Mb, e)
            # use raw numerator/denominator pieces to check unbiasedness of the building blocks
            est[e].append([g.dist2, Ma.trC(e), Ma.trC2(e), g.sn_a * g.R2a**2, g.nn * g.R2a**2])
    tru = [d @ d, np.trace(Ca), np.trace(Ca @ Ca), d @ Ca @ d, np.trace(Ca @ Cb)]
    ub = np.mean(est["unbiased"], 0)
    pl = np.mean(est["plugin"], 0)
    for i, t in enumerate(tru):
        assert ub[i] == pytest.approx(t, rel=0.06), (i, ub[i], t)
    # plug-in D is much smaller than the true D at P = 30
    D_pl = pl[1] ** 2 / pl[2]
    assert D_pl < 0.7 * true["Da"]


def test_unbiased_theory_matches_finite_population_simulation():
    """Prototype learning on P=30 finite samples (without replacement): averaged over populations the
    error equals the population error, which SI.34 + unbiased geometry predicts better than plug-in."""
    rng = np.random.default_rng(4)
    N = 200
    Aa, Ab = _pop(rng, N), _pop(rng, N) * 1.2
    d = rng.standard_normal(N)
    d = 0.9 * d / np.linalg.norm(d)
    res = {k: [] for k in ["sim", "plugin", "unbiased"]}
    m = 5
    for _ in range(150):
        Xa = rng.standard_normal((30, Aa.shape[1])) @ Aa.T
        Xb = d + rng.standard_normal((30, Ab.shape[1])) @ Ab.T
        ea, eb = prototype_error(Xa, Xb, m, n_episodes=300, rng=rng)
        res["sim"].append((ea + eb) / 2)
        t = task_theory(Xa, Xb, ms=(m,), variants=("si34",))
        for e in ("plugin", "unbiased"):
            res[e].append(t["pred"][(e, "si34", m)]["err"])
    sim, pl, ub = (np.mean(res[k]) for k in ["sim", "plugin", "unbiased"])
    assert abs(ub - sim) < 0.01, (sim, pl, ub)
    assert abs(ub - sim) < abs(pl - sim)


def test_si34_population_limit():
    """With huge P, plug-in and unbiased estimators agree."""
    rng = np.random.default_rng(5)
    A = _pop(rng, 100, 30)
    Xa = rng.standard_normal((5000, 30)) @ A.T
    Xb = 0.5 + rng.standard_normal((5000, 30)) @ A.T
    t = task_theory(Xa, Xb, ms=(1, 5), variants=("si34",))
    for m in (1, 5):
        assert t["pred"][("plugin", "si34", m)]["err"] == pytest.approx(
            t["pred"][("unbiased", "si34", m)]["err"], abs=0.005)


def test_eq1_matches_paper_formula():
    rng = np.random.default_rng(5)
    Ma = Manifold.from_points(rng.standard_normal((50, 30)))
    Mb = Manifold.from_points(rng.standard_normal((60, 30)) * 1.3 + 0.5)
    g = pair_geometry(Ma, Mb)
    for m in (1, 5):
        expected = 0.5 * (g.signal + (g.R2_ratio - 1) / m) / np.sqrt(1 / g.Da / m + g.sn_b / m + g.sn_a)
        assert snr(g, m, "eq1") == pytest.approx(expected)


def test_prototype_gram_matches_bruteforce():
    rng = np.random.default_rng(6)
    Xa, Xb = rng.standard_normal((12, 7)), rng.standard_normal((15, 7)) + 0.4
    m = 3
    ea, eb = prototype_error(Xa, Xb, m, n_episodes=300, rng=7, return_episodes=True)
    # brute force with the same random draws
    r = np.random.default_rng(7)
    Sa = np.argsort(r.random((300, 12)), axis=1)[:, :m]
    Sb = np.argsort(r.random((300, 15)), axis=1)[:, :m]
    for e in range(0, 300, 37):
        pa, pb = Xa[Sa[e]].mean(0), Xb[Sb[e]].mean(0)
        qa = [i for i in range(12) if i not in Sa[e]]
        errs = [np.sum((Xa[i] - pa) ** 2) > np.sum((Xa[i] - pb) ** 2) for i in qa]
        assert ea[e] == pytest.approx(np.mean(errs))
        qb = [i for i in range(15) if i not in Sb[e]]
        errs = [np.sum((Xb[i] - pb) ** 2) > np.sum((Xb[i] - pa) ** 2) for i in qb]
        assert eb[e] == pytest.approx(np.mean(errs))


def test_theory_vs_simulation_gaussian_quick():
    """End-to-end: H(SNR) from SI.34 should match the empirical error on high-D Gaussian manifolds."""
    rng = np.random.default_rng(8)
    N, D = 200, 50
    Aa = np.linalg.qr(rng.standard_normal((N, D)))[0] * 1.0
    Ab = np.linalg.qr(rng.standard_normal((N, D)))[0] * 1.0
    d = rng.standard_normal(N)
    d *= 1.2 / np.linalg.norm(d)
    for m in (1, 5):
        ea, eb = prototype_error_gaussian(np.zeros(N), Aa, d, Ab, m, n_episodes=40000, rng=9)
        Ca, Cb = Aa @ Aa.T, Ab @ Ab.T
        # population geometry via huge samples is slow; use exact traces through task_theory on samples
        Xa = rng.standard_normal((20000, D)) @ Aa.T
        Xb = d + rng.standard_normal((20000, D)) @ Ab.T
        pred = task_theory(Xa, Xb, ms=(m,), variants=("si34",))["pred"][("plugin", "si34", m)]
        assert ea == pytest.approx(pred["err_a"], abs=0.015)
        assert eb == pytest.approx(pred["err_b"], abs=0.015)
