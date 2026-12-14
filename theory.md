# Geometric theory of few-shot prototype learning (Sorscher, Ganguli & Sompolinsky, PNAS 2022)

Sources read: main text (PMC9618072, full-text XML via Europe PMC), SI Appendix (`pnas.2200800119.sapp.pdf`,
section 3 "A geometric theory of few-shot learning", Eqs. SI.15–SI.34), and the authors' code
(github.com/bsorsch/geometry-fewshot-learning, `Embeddings.ipynb::compute_geometry`, `Synthetic experiments.ipynb`).

## 1. Learner

Two concepts *a*, *b*. Each concept is a point cloud (a "concept manifold") in R^N.
An m-shot episode draws m training examples of each concept and forms prototypes

    x̄_a = (1/m) Σ_μ x_a^μ ,   x̄_b = (1/m) Σ_μ x_b^μ .

A test example ξ of concept *a* is classified correctly if it is closer (Euclidean) to x̄_a than to x̄_b, i.e. if

    h = ½‖ξ − x̄_b‖² − ½‖ξ − x̄_a‖² > 0

(equivalently a linear readout w = x̄_a − x̄_b with threshold β = w·(x̄_a + x̄_b)/2).
The generalization error on concept *a* is ε_a = P[h ≤ 0]; the task error is ε = (ε_a + ε_b)/2.

## 2. Geometric quantities (how each is computed from a point cloud)

For concept *a* with P_a points stacked in a P_a × N matrix X_a:

| Symbol | Definition | Computation from the point cloud |
|---|---|---|
| x_0^a | centroid | `X_a.mean(0)` |
| C_a | covariance | `(X_a − x_0^a)ᵀ(X_a − x_0^a) / P_a` (population normalization, as in the paper, Eq. 4) |
| u_i^a, λ_i^a | principal axes / variances | eigenvectors / eigenvalues of C_a. In the paper's notation λ_i = R_i²/D_tot (SI) or R_i²/P (Methods K, where R_i are the singular values of the centered data) |
| R_a² | mean squared radius (total variance) | R_a² = Σ_i λ_i^a = tr C_a = mean_k ‖x_k − x_0^a‖². In the authors' code: `(Rs**2).mean(-1)` with `Rs` = singular values of the centered data, which equals Σλ. |
| D_a | participation-ratio dimension | D_a = (Σ_i λ_i)² / Σ_i λ_i² = (tr C_a)² / tr(C_a²) |
| ‖Δx_0‖² | **signal** | ‖x_0^a − x_0^b‖² / R_a² (normalized by the radius of the *test* manifold a) |
| R_b²R_a⁻² − 1 | **bias** | tr C_b / tr C_a − 1 |
| ‖Δx_0·U_a‖² | **signal–noise overlap** (test manifold) | Δᵀ C_a Δ / (tr C_a)², with Δ = x_0^a − x_0^b. Equivalently signal × csa, where csa = Σ_i λ_i^a (u_i^a·Δ̂)² / Σ_i λ_i^a (code: `csa`) |
| ‖Δx_0·U_b‖² | signal–noise overlap (training manifold b) | Δᵀ C_b Δ / (tr C_a)² (note normalization by R_a², as in code `csb`) |
| ‖U_aᵀU_b‖_F² | noise–noise overlap | tr(C_a C_b) / (tr C_a)² (code: `ss`) |

Here U_a ≡ [R_1^a u_1^a, …]/√(R_a²) is the radius-weighted basis, so U_a U_aᵀ ∝ C_a.
For N ≫ P everything is computed via P×P Gram matrices: tr(C_a²) = ‖X̃_a X̃_aᵀ‖_F²/P_a², tr(C_aC_b) = ‖X̃_a X̃_bᵀ‖_F²/(P_aP_b), ΔᵀC_aΔ = ‖X̃_aΔ‖²/P_a (X̃ = centered data).

## 3. SNR and error

The error is mapped from an SNR through the Gaussian tail function

    ε_a = H(SNR_a),   H(x) = ∫_x^∞ dt e^{−t²/2}/√(2π) = ½ erfc(x/√2).

### 3a. Main-text Eq. 1 ("dominant terms"; variant `eq1`)

    SNR_a = ½ [ ‖Δx_0‖² + (R_b² R_a⁻² − 1)/m ] / sqrt( D_a⁻¹/m + ‖Δx_0·U_b‖²/m + ‖Δx_0·U_a‖² )

Four interpretable terms: **signal** ‖Δx_0‖², **bias** (R_b²/R_a² − 1)/m, **dimension** D_a⁻¹/m,
**signal–noise overlaps** ‖Δx_0·U_b‖²/m + ‖Δx_0·U_a‖².
As m → ∞: SNR_a → ½‖Δx_0‖²/‖Δx_0·U_a‖ (prototype learning cannot remove test-example noise along Δx_0).

### 3b. Full SI expression (Eq. SI.34; variant `si34`)

    μ  = ½‖Δx_0‖² + ½(R_b²R_a⁻² − 1)/m
    σ² = D_a⁻¹/m + D_a⁻¹/(2m²)·(1 − D_a/(m D_tot^a)) + D_b⁻¹/(2m²)·(R_b²/R_a²)²·(1 − D_b/(m D_tot^b))
         + ‖Δx_0·U_a‖² + ‖Δx_0·U_b‖²/m + ‖U_aᵀU_b‖_F²/m
    SNR_a = μ/σ

The extra terms are the variances of the two bias terms (‖ξ̄_a‖², ‖ξ̄_b‖²) and the noise–noise overlap.
The (1 − D/(mD_tot)) factors come from the paper's assumption that points lie on the surface of an ellipsoid
(s ~ Unif(S^{D_tot−1})); for Gaussian manifolds (D_tot → ∞) they equal 1. The SI says the authors use SI.34 for m ≤ 3.
**Our default for D_tot is ∞ (Gaussian), configurable.**

Note on the authors' code: `Embeddings.ipynb` cell 68 writes the third noise term as `(R_b²/R_a²)/D_a/(2m²)`
rather than the SI's `(R_b²/R_a²)²/D_b/(2m²)`. Our own derivation (below) agrees with the SI text, so we follow the SI.

### 3c. Derivation check (Gaussian manifolds)

Let ξ ~ N(0, C_a) be the test noise, ξ̄_a ~ N(0, C_a/m), ξ̄_b ~ N(0, C_b/m) the prototype noise, Δ = x_0^a − x_0^b. Then

    h = ½‖Δ‖² + Δ·ξ − Δ·ξ̄_b + ½‖ξ̄_b‖² − ½‖ξ̄_a‖² − ξ·ξ̄_b + ξ·ξ̄_a .

For a Gaussian vector z with covariance Σ and h = c + bᵀz + zᵀAz: E h = c + tr(AΣ), Var h = bᵀΣb + 2tr(AΣAΣ).
Plugging in gives exactly SI.34 (with D_tot = ∞) after dividing by R_a² (mean) and R_a⁴ (variance). We use this
quadratic-form identity in `geometry/theory.py` and verify it numerically in the unit tests.

### 3d. Finite-population extension (variant `fpc`; our addition, not in the paper)

Our concept manifolds are small (P ≈ 30–60 words), and both the simulated learner and the LLM task draw support and
query examples **without replacement** from the same finite set (the query is never in the support set). For a
finite population with covariance C (normalized by P), drawing distinct examples gives

    Cov(ξ̄_a) = g·C_a,  g = (P_a − m)/(m(P_a − 1));     Cov(ξ̄_b) = g_b·C_b,  g_b = (P_b − m)/(m(P_b − 1));
    Cov(ξ, ξ̄_a) = k·C_a,  k = −1/(P_a − 1).

Using the same Gaussian quadratic-form identity:

    μ  = ½‖Δx_0‖² + ½(g_b R_b²/R_a² − g) + k
    σ² = ‖Δx_0·U_a‖² + g_b‖Δx_0·U_b‖² + D_a⁻¹[k²/2 + g(1 − k) + (k − g)²/2]
         + g_b‖U_aᵀU_b‖_F² + (g_b²/2)(R_b²/R_a²)² D_b⁻¹

For P → ∞ (g → 1/m, g_b → 1/m, k → 0) this reduces exactly to SI.34 with D_tot = ∞. The finite-P terms make the
query "repelled" from its own class prototype (k < 0) and shrink prototype noise. We report Eq. 1 ("paper theory")
alongside `fpc`, and validate both against simulation (Section 4).

## 4. Validation protocol (gate)

`geometry/validate_synthetic.py` builds Gaussian manifolds with controlled centroid separation, radii, dimension
(participation ratio) and signal–noise overlap, runs an actual m-shot prototype learner (Monte-Carlo episodes), and
compares the empirical error with H(SNR) for m ∈ {1, 2, 5, 10}. It also reproduces the paper's four single-factor
sweeps (Fig. 2E–H) and tests finite populations (P = 30–60) drawn without replacement. See `results/synthetic/` and
`LOG.md` for the outcome.

## 5. Mapping onto the LLM experiment

* Concept = semantic category (e.g. *mammal*); manifold points = representations of its member words at a given
  layer (last token of the word), either context-free (mean over neutral templates) or in-prompt (mean of the word's
  hidden state over the few-shot prompts it appeared in, per m).
* Task = binary split (a, b). Theory error ε = ½[H(SNR_a) + H(SNR_b)]; simulated prototype error is measured by
  Monte-Carlo episodes on the same point clouds with support/query drawn without replacement exactly as in the LLM
  prompts.
