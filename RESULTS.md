# Does representational geometry predict LLM in-context few-shot categorization?

PHYS 240 / NEURO 240 final project.

## Summary

* **Task-level prediction works.** The few-shot theory of Sorscher, Ganguli & Sompolinsky (2022), computed from an
  LLM's own word representations, strongly predicts *which* categorization tasks the LLM finds hard in context.
  * Across 115 tasks: Pearson r = 0.80–0.98, depending on model and number of shots m.
  * On the 101 non-control tasks: Spearman ρ = 0.82–0.92.
  * Within difficulty tiers: ρ = 0.59–0.84.
  * Split-half cross-validated r = 0.89 / 0.93 / 0.95 for Qwen2.5-1.5B / 3B / 7B.
  * Random-split control tasks sit at chance for the LLM, the theory and every baseline.
* **Implementation validated.** On the same representations, theory and a simulated prototype learner agree
  with r ≥ 0.97 (MAE ≤ 0.01). This required an unbiased-geometry extension of the paper's estimator, because
  categories have only 18–50 words.
* **What is not shown.** The theory's success is mostly the **signal** term, the normalized centroid distance.
  * In rank terms the full theory never beats normalized centroid distance on its own.
  * It does beat a linear probe, centered cosine distance, and the in-context prototype rule, by Δρ ≈ 0.04–0.18.
  * Its added value over signal alone is the *functional form*: H(SNR) captures the saturating accuracy curve
    (linear CV R² 0.90 vs 0.45 at 7B, m = 10), and signal–noise overlap has a modest independent effect.
* **The LLM is not literally a prototype learner on its states.**
  * It is far less sample-efficient. Accuracy matches the theory evaluated at an effective number of shots
    m_eff ≈ 0.25–0.65 m (raw), or ≈ 0.6–1.6 m after removing prompt-level label bias. m_eff grows with scale.
  * At m ≤ 2, positional label heuristics (recency in 1.5B, *alternation* in 3B/7B) dominate behavior.
  * Trial by trial, LLM errors agree only weakly with the prototype rule: κ ≈ 0.1–0.2, against an LLM
    self-consistency ceiling of ≈ 0.45–0.5.
* **Geometry is family-shared, not model-specific.** Any Qwen model's geometry predicts every Qwen model's
  behavior equally well. Qwen geometry beats an external sentence-embedding model (MiniLM) by Δρ ≈ 0.05–0.14.
* **Agreement grows with scale.** Within-tier correlation, CV R², trial-level κ, item-level typicality effects
  and the prediction of learning-curve gains all increase from 1.5B to 7B.

---

## 1. Question

Sorscher, Ganguli & Sompolinsky (PNAS 2022) showed that for a **prototype learner** on frozen representations
(vision DNNs, macaque IT), m-shot error obeys ε = H(SNR). The SNR depends on four geometric properties of the two
concept manifolds: **signal** (centroid separation / radius), **bias** (radius mismatch), **dimension**
(participation ratio) and **signal–noise overlap**. In that work the researchers implement the prototype rule
themselves; LLM in-context learning (ICL) is never tested.

**Question.** When a base LLM is prompted with a few-shot categorization task with arbitrary labels, does the
theory, computed from the LLM's *own* internal representations of the concepts, predict the LLM's actual accuracy
across many tasks of varying difficulty? Where does it succeed or fail across layers, task difficulty, number of
shots, representation choice and model scale?

**Three-way comparison per task:**
* (a) **theory**: H(SNR) from measured geometry;
* (b) **simulated prototype learner** on the same representations;
* (c) **LLM behavior**.

(a) vs (b) validates the implementation; (b)/(a) vs (c) is the scientific question.

Prior work (`prior_work.md`): Schrage, Irie & Sompolinsky (2024) computed this geometry on LLM concept embeddings
without testing ICL behavior. Xiong et al. (2026) related a manifold SNR to ICL accuracy on sentence tasks defined
by the model's own representation axes. We found no prior test of the closed-form error prediction, including its
m-dependence, against LLM in-context categorization of natural categories.

## 2. Methods

Full details, every decision and every self-check are in `LOG.md`; the equations are in `theory.md`.

**Theory.**
* Implemented the main-text Eq. 1 and the full SI expression Eq. SI.34. Re-derived SI.34 for Gaussian manifolds;
  it agrees with the SI. One term in the authors' notebook differs from the SI; we follow the SI.
* Our manifolds have only P = 18–50 words in N = 1.5–3.6k dimensions, which biases the paper's plug-in estimators.
  The plug-in participation ratio is pulled towards P and the plug-in signal is inflated.
* **Extension:** SI.34 evaluated at *unbiased* estimates of the population geometry: unbiased ‖Δx₀‖²; Srivastava
  (2005) unbiased tr Σ²; bias-corrected signal–noise overlaps; tr(S_aS_b).
* **Justification:** exchangeability. A random subset of m+1 distinct words from P i.i.d. words is itself an i.i.d.
  sample, so the population theory predicts the without-replacement experiment.
* A first attempt, which treated the empirical cloud as a Gaussian, failed its unit test and was discarded
  (`LOG.md` §1).

**Validation gate (passed; `results/synthetic/`).**

![synthetic sweeps](results/synthetic/sweeps.png)

* *Single-factor sweeps:* SI.34 (solid) matches an actual m-shot prototype learner (dots) on Gaussian manifolds
  across signal, bias, dimension and overlap sweeps (paper Fig. 2E–H), for m ∈ {1,2,5,10}. The exception is very
  low dimension (D ≲ 6), where the high-D Gaussian approximation is expected to fail. Eq. 1 (dotted) under-predicts
  error at m ≤ 2, as the paper's SI notes.
* *Random manifold pairs:* across 150 random pairs, r = 0.993–0.998 with MAE 0.010–0.022.
* *Finite populations:* for P = 30–60 sampled without replacement, unbiased SI.34 gives r = 0.992–0.997 with
  MAE ≤ 0.017.

**Stimuli** (`data/`). THINGS concepts (Hebart et al. 2019) with 53 human-curated categories and THINGSplus property
norms. Filters: single words, no homonyms, Zipf ≥ 2. Result: 1,002 words in 115 binary tasks.

| tier | n | construction | examples |
|---|---|---|---|
| easy | 36 | categories from different domains (living / food / body / artifact) | mammal vs vehicle, fruit vs tool |
| medium | 35 | sibling categories within a domain | mammal vs bird, fruit vs vegetable, tool vs clothing |
| hard | 30 | WordNet sub-orders; nested sub-category vs rest; semantically associated categories; property-tercile splits | carnivore vs ungulate; outerwear vs other clothing; kitchen tool vs kitchen appliance; large vs small vehicles |
| control | 14 | random halves of one category or of the union of two | mammal random half 1 vs 2 |

**Models.** Qwen2.5-1.5B, -3B and -7B base models. Gemma/Llama are gated and no HF token was available. Runs used
an Apple M3 Max via MPS, with fp32 for 1.5B/3B and fp16 for 7B.

**Behavior.**
* Prompts: `Input: <word>\nLabel: <label>\n` × 2m in random order, then the query. Labels A/B (primary) and foo/bar.
* Both label assignments are run for every support set.
* Score: compare log p(label₁) vs log p(label₂) at the answer position.
* Sampling: 24 support sets × 2 assignments × 4 queries per (task, m, label set); m ∈ {1,2,5,10}.
  That is 176,640 prompts per model, with identical draws across models and label sets.
* The support block is KV-cached and shared by its queries. A self-check confirmed identical log-probs to
  unbatched prompts (0.0000 in fp32; 0.011 nats in fp16).
* Example prompts: `results/example_prompts.txt`.
* Secondary metric: **calibrated** accuracy, which subtracts the mean label logit over the 4 balanced queries
  sharing a support block. This removes prompt-level label bias.

**Representations** (residual stream, every layer, last token of the word):
1. *context-free*: mean over 5 neutral templates;
2. *in-prompt* (**primary, chosen a priori**): the word's mean hidden state over all few-shot prompts with that m;
3. *in-context prototype*: the prototype rule applied to the actual hidden states of the support and query words
   inside each individual prompt.

**Analysis.**
* Primary predictor: SI.34 with unbiased geometry on in-prompt manifolds.
* The layer L* is chosen **without behavioral data**, as the layer of highest simulated-prototype accuracy.
  Post-hoc best layers are reported separately; they give at most +0.03 in r.
* Correlations across tasks use 1,000-sample task-bootstrap CIs.
* Baselines: centroid cosine distance (raw / centered), normalized centroid distance, and 5-fold CV logistic-probe
  accuracy, compared with paired bootstrap tests.
* Controls and confounds: random-split tasks, word frequency (`wordfreq`) and tokenization.
* Further analyses: within-tier and partial correlations, CV nested regressions, effective-shots fit, trial-level
  error consistency, item-level typicality, positional heuristics, cross-model and external-embedding prediction,
  and failure analysis.

## 3. Results

### 3.1 Behavior

Table A gives mean accuracy with A/B labels, with calibrated accuracy in parentheses.

| model | tier | m=1 | m=2 | m=5 | m=10 |
|:--|:--|:--|:--|:--|:--|
| 1.5B | easy | 0.65 (0.78) | 0.67 (0.90) | 0.88 (0.97) | 0.96 (0.99) |
| 1.5B | medium | 0.60 (0.72) | 0.61 (0.82) | 0.80 (0.90) | 0.88 (0.95) |
| 1.5B | hard | 0.54 (0.60) | 0.56 (0.69) | 0.67 (0.79) | 0.74 (0.83) |
| 1.5B | control | 0.49 (0.49) | 0.51 (0.53) | 0.51 (0.50) | 0.51 (0.52) |
| 3B | easy | 0.68 (0.89) | 0.82 (0.96) | 0.95 (0.99) | 0.98 (1.00) |
| 3B | medium | 0.62 (0.79) | 0.73 (0.89) | 0.88 (0.95) | 0.95 (0.98) |
| 3B | hard | 0.55 (0.65) | 0.61 (0.72) | 0.75 (0.84) | 0.82 (0.87) |
| 3B | control | 0.51 (0.48) | 0.52 (0.55) | 0.50 (0.50) | 0.50 (0.51) |
| 7B | easy | 0.78 (0.92) | 0.89 (0.97) | 0.97 (0.99) | 0.99 (1.00) |
| 7B | medium | 0.74 (0.86) | 0.82 (0.92) | 0.92 (0.97) | 0.97 (0.99) |
| 7B | hard | 0.62 (0.69) | 0.68 (0.77) | 0.81 (0.86) | 0.85 (0.89) |
| 7B | control | 0.49 (0.47) | 0.52 (0.53) | 0.51 (0.51) | 0.50 (0.50) |

* **Self-checks passed.** Accuracy is graded by tier, controls are at chance, and accuracy improves with m and
  with scale.
* **Label sets agree.** foo/bar and A/B task accuracies correlate at r = 0.90–0.99 for m ≥ 2.
* **foo/bar at m = 1 is at chance for 3B and 7B** (≈ 0.51; `results/comparison/acc_vs_m_models.png`), so
  arbitrary non-letter labels need at least two examples.
* **At m = 1 the model is unsure of the format:** only 54% / 62% / 69% of next-token probability falls on the two
  labels (1.5B / 3B / 7B), vs ≥ 98% at m ≥ 5.

### 3.2 (a) vs (b): the theory is correctly implemented on LLM manifolds

![theory vs sim](results/qwen2.5-7b/figures/theory_vs_sim_ip.png)

* On the LLMs' own word manifolds, SI.34 with unbiased geometry matches the simulated prototype learner with
  r ≥ 0.97 at every layer, model and m, and MAE 0.003–0.010 at L*.
* The paper's Eq. 1 with the paper's plug-in estimator systematically under-predicts error (MAE ≈ 0.025), as on
  the synthetic small-P populations.
* Rank correlations with behavior are nearly identical for the two versions (Table C), so this choice does not
  drive any conclusion below.

### 3.3 (a)/(b) vs (c): the theory predicts which tasks are hard

**Key figure: correlation with LLM accuracy vs layer.** The plot shows Qwen2.5-7B, all tasks, with context-free
geometry on top and in-prompt geometry on the bottom. Black is the theory with a 95% CI band, grey is
theory-vs-simulation (validation), and dotted lines are baselines.

![corr vs layer 7B](results/qwen2.5-7b/figures/corr_vs_layer.png)

**Within-tier version (tier means removed), all three models vs relative depth:**

![within-tier corr vs depth](results/comparison/corr_vs_depth_withintier.png)

**Theory-predicted vs LLM accuracy at the a-priori layer** (7B; per-model versions in `results/<model>/figures/`):

![scatter 7B](results/qwen2.5-7b/figures/scatter_theory_vs_llm_ip.png)

Table B: theory (SI.34, unbiased, in-prompt, a-priori layer L*) vs LLM accuracy across tasks.

| model (L*) | m | Pearson r, all 115 [95% CI] | Spearman ρ, 101 non-control [CI] | within-tier ρ | partial r given tier | CV R² theory | CV R² tier only |
|:--|--:|:--|:--|--:|--:|--:|--:|
| 1.5B (9/28) | 1 | 0.86 [0.82, 0.89] | 0.85 [0.79, 0.89] | 0.62 | 0.61 | 0.65 | 0.43 |
| 1.5B | 2 | 0.80 [0.75, 0.85] | 0.82 [0.74, 0.88] | 0.65 | 0.58 | 0.55 | 0.35 |
| 1.5B | 5 | 0.90 [0.86, 0.92] | 0.89 [0.84, 0.92] | 0.73 | 0.65 | 0.68 | 0.51 |
| 1.5B | 10 | 0.92 [0.88, 0.94] | 0.90 [0.84, 0.93] | 0.77 | 0.72 | 0.70 | 0.54 |
| 3B (14/36) | 1 | 0.87 [0.83, 0.90] | 0.88 [0.83, 0.92] | 0.67 | 0.67 | 0.69 | 0.44 |
| 3B | 2 | 0.89 [0.86, 0.92] | 0.87 [0.81, 0.91] | 0.59 | 0.60 | 0.71 | 0.56 |
| 3B | 5 | 0.95 [0.93, 0.97] | 0.91 [0.86, 0.93] | 0.78 | 0.76 | 0.78 | 0.51 |
| 3B | 10 | 0.97 [0.95, 0.98] | 0.92 [0.88, 0.95] | 0.84 | 0.84 | 0.83 | 0.49 |
| 7B (13/28) | 1 | 0.89 [0.85, 0.92] | 0.83 [0.75, 0.88] | 0.73 | 0.74 | 0.69 | 0.40 |
| 7B | 2 | 0.95 [0.92, 0.96] | 0.91 [0.86, 0.94] | 0.77 | 0.78 | 0.81 | 0.53 |
| 7B | 5 | 0.98 [0.96, 0.99] | 0.91 [0.85, 0.94] | 0.83 | 0.87 | 0.86 | 0.45 |
| 7B | 10 | 0.98 [0.97, 0.99] | 0.89 [0.83, 0.93] | 0.78 | 0.91 | 0.90 | 0.37 |

**Notes on Table B.**
* *Not only tier differences.* The prediction is not just "easy tasks are easy". Within tiers the correlation
  remains 0.59–0.84. The theory explains far more variance than the a-priori tier labels (CV R² 0.55–0.90 vs
  0.35–0.56), and tier labels add little once theory is known (ΔR² ≤ 0.07; `nested_regressions.csv`).
* *Agreement grows with scale.* Partial r given tier rises from 0.58–0.72 (1.5B) to 0.74–0.91 (7B); split-half
  CV r rises 0.89 → 0.93 → 0.95.
* *Layer matters little* (key figure). Correlations are high from the embedding layer onward: relative depth 0
  already gives ρ ≈ 0.8. They plateau over most of the network with a slight dip at the very top. The a-priori
  layers (L* = 9/28, 14/36, 13/28, about 1/3–1/2 depth) are within 0.03 of the post-hoc best layer.
* *Representation choice matters little.* Context-free and in-prompt word-mean geometry give nearly identical
  predictions (`headline_table.md`). The per-trial in-context prototype is a *worse* predictor (Table C), because
  its states are contaminated by prompt position (§3.5).
* *Frequency and tokenization are not confounds.* Word frequency and multi-token fraction correlate only weakly
  with LLM accuracy (|ρ| ≤ 0.28). Partialling them out leaves r(theory, LLM) unchanged (e.g. 0.85 → 0.85 for
  1.5B at m = 10), and they have negative CV R² on their own.

### 3.4 Does the full theory beat simpler measures of category separation?

Table C: Spearman ρ with LLM accuracy at L* (in-prompt), averaged over m, given as non-control / within-tier.

| predictor | 1.5B | 3B | 7B |
|:--|:--|:--|:--|
| **theory (SI.34, unbiased)** | 0.86 / 0.69 | 0.90 / 0.72 | 0.88 / 0.78 |
| theory (Eq. 1, plug-in) | 0.87 / 0.72 | 0.90 / 0.74 | 0.88 / 0.79 |
| simulated prototype | 0.86 / 0.69 | 0.88 / 0.69 | 0.88 / 0.78 |
| in-context prototype (per-trial states) | 0.82 / 0.64 | 0.83 / 0.63 | 0.83 / 0.70 |
| normalized centroid distance (≈ signal) | 0.86 / 0.68 | 0.88 / 0.67 | 0.88 / 0.71 |
| centroid cosine distance (raw) | 0.85 / 0.68 | 0.88 / 0.69 | 0.84 / 0.67 |
| centroid cosine distance (centered) | 0.74 / 0.39 | 0.79 / 0.45 | 0.71 / 0.36 |
| linear-probe accuracy (5-fold CV) | 0.72 / 0.48 | 0.72 / 0.49 | 0.76 / 0.61 |

![baselines 7B](results/qwen2.5-7b/figures/baselines.png)

Paired bootstrap tests (`tables/theory_vs_baselines_tests.csv`):
* **The theory beats** the linear probe (Δρ = +0.13 to +0.17, significant at every m in every model), centered
  cosine distance (+0.10 to +0.18) and the in-context prototype (+0.04 to +0.07).
  * The linear probe being *worse* is informative. LLM ICL difficulty tracks how far apart the class means are
    relative to their spread, i.e. a mean-based readout, not whether the categories are linearly separable at all.
* **The theory beats raw cosine distance only for 7B** (Δρ = +0.04, 4/4 m significant).
* **The theory does not beat normalized centroid distance** (Δρ = +0.006 to +0.012, n.s. in 10 of 12 tests),
  i.e. the signal term alone. In rank terms, the theory's predictive power is essentially its signal term.

The finer structure appears in two places.

1. **Functional form.** H(SNR) saturates correctly, so in linear (not rank) terms the theory's advantage over raw
   distance grows with scale. At 7B, m = 10, CV R² is 0.90 for the theory vs 0.45 for normalized distance; at 1.5B
   the two are similar (0.70 vs 0.67).
2. **Non-signal geometric terms** (Table I; Spearman ρ with LLM accuracy at m = 5, non-control, given as raw /
   partial ρ controlling for signal):

| quantity | 1.5B | 3B | 7B |
|:--|:--|:--|:--|
| signal ‖Δx₀‖² | 0.89 / — | 0.91 / — | 0.89 / — |
| \|bias\| | 0.11 / 0.07 | 0.10 / −0.03 | 0.19 / 0.02 |
| dimension D | −0.21 / 0.01 | −0.20 / 0.03 | −0.17 / −0.10 |
| signal–noise overlap ÷ signal | −0.51 / −0.26 | −0.48 / −0.18 | −0.65 / **−0.43** |
| full SNR (SI.34) | 0.89 / 0.19 | 0.91 / 0.20 | 0.91 / **0.37** |

![geometry terms 7B](results/qwen2.5-7b/figures/geometry_terms_m5.png)

* **Signal–noise overlap** has the predicted sign: more of a manifold's variance along the centroid-difference
  direction means lower LLM accuracy. The effect survives controlling for signal and is strongest at 7B
  (partial ρ = −0.43).
* **Dimension** does *not* show the predicted benefit. The raw correlation is negative and the partial is ≈ 0.
  In these LLM word manifolds, larger D goes with smaller relative separation.
* **Bias** has no detectable effect on the LLM.
* Overall, the full SNR carries information beyond signal (partial ρ = 0.19–0.37), increasingly so with scale.

### 3.5 Where the prototype-learner account fails

**(i) Sample efficiency and the m-dependence.** Taken at face value, the theory over-predicts LLM accuracy at small
m (`acc_vs_m.png`).

![acc vs m](results/comparison/acc_vs_m_models.png)

Table E fits a single *effective number of shots* per m and model, the m_eff at which the theory best matches LLM
accuracy across non-control tasks. "RMSE" is the error of that fit; "RMSE at m" is the error at the true m.

| m | m_eff 1.5B | m_eff 3B | m_eff 7B | calibrated m_eff 1.5B | calibrated 3B | calibrated 7B | RMSE at m_eff (1.5B/3B/7B) | RMSE at m (1.5B/3B/7B) |
|--:|--:|--:|--:|--:|--:|--:|:--|:--|
| 1 | 0.24 | 0.31 | 0.64 | 0.63 | 1.27 | 1.65 | 0.036 / 0.039 / 0.060 | 0.175 / 0.150 / 0.084 |
| 2 | 0.27 | 0.70 | 1.16 | 1.35 | 2.54 | 3.15 | 0.042 / 0.053 / 0.048 | 0.243 / 0.136 / 0.077 |
| 5 | 1.11 | 2.15 | 3.60 | 3.36 | 6.85 | 8.00 | 0.053 / 0.047 / 0.037 | 0.143 / 0.077 / 0.042 |
| 10 | 2.30 | 4.98 | 6.36 | 5.94 | 11.47 | 12.46 | 0.048 / 0.036 / 0.027 | 0.103 / 0.049 / 0.033 |

* With one parameter per m, the theory fits absolute LLM accuracy across all tasks to within ≈ 0.03–0.06.
* The LLM extracts as much category information from m examples as an ideal prototype learner on its own
  representations would from **0.25–0.65 m** examples.
* After removing prompt-level label bias it extracts as much as from **0.6–1.6 m** examples; 3B and 7B are then
  as efficient as, or slightly more efficient than, the prototype learner.
* Efficiency rises with scale.
* *Learning curves:* whether the theory predicts *which tasks gain most* from more examples flips with scale.
  ρ(predicted gain, observed gain, m = 1→10) = −0.22 [−0.40, −0.04] for 1.5B, +0.34 for 3B and +0.57 [0.41, 0.70]
  for 7B. The small model's learning curve is dominated by learning the *format*: its largest gains come on easy
  tasks, where the prototype learner is already at ceiling at m = 1.

**(ii) Positional label heuristics dominate at small m** (an investigated surprise: negative trial-level agreement
for 3B/7B at m = 1, κ = −0.27 / −0.34). The plot shows Qwen2.5-3B.

![order effects 3B](results/qwen2.5-3b/figures/order_effects.png)

* *Label alternation.* At m = 1 the 3B model is 93% correct when the query's class differs from the last
  example's class but 31% when it matches; 7B gives 92% vs 53%. The models expect labels to alternate.
  1.5B instead shows mild *recency* at m ≤ 2, and alternation at m ≥ 5.
* *Recency in the states.* The in-prompt *hidden states* are strongly recency-weighted: the query's state lies
  closer to the most recent support word. The per-trial in-context prototype rule is 93–99% correct when the query
  matches the last example's class and 13–47% when it does not.
* Calibration removes the behavioral heuristic completely (e.g. 3B: 0.80 vs 0.78). Counterbalancing makes the
  two cases exactly 50/50, so task-level accuracies are unbiased but noisier.

**(iii) Trial-level coupling is weak** (Table F; κ = error consistency between LLM and prototype decisions on
identical trials).

| model | m | κ LLM vs in-context prototype | κ calibrated LLM vs static-vector prototype | κ LLM self (A/B vs foo/bar, calibrated) | item ρ: typicality → LLM | item ρ: LLM self |
|:--|--:|--:|--:|--:|--:|--:|
| 1.5B | 1 / 2 / 5 / 10 | 0.11 / 0.06 / 0.08 / 0.10 | 0.08 / 0.11 / 0.10 / 0.12 | 0.18 / 0.27 / 0.43 / 0.44 | 0.11 / 0.06 / 0.18 / 0.22 | 0.18 / 0.64 / 0.60 / 0.59 |
| 3B | 1 / 2 / 5 / 10 | −0.27 / 0.02 / 0.10 / 0.16 | 0.12 / 0.11 / 0.13 / 0.13 | 0.20 / 0.39 / 0.43 / 0.52 | 0.06 / 0.11 / 0.22 / 0.26 | 0.76 / 0.49 / 0.57 / 0.63 |
| 7B | 1 / 2 / 5 / 10 | −0.34 / 0.13 / 0.19 / 0.22 | 0.12 / 0.14 / 0.16 / 0.18 | 0.29 / 0.30 / 0.45 / 0.49 | 0.13 / 0.19 / 0.26 / 0.32 | 0.53 / 0.47 / 0.58 / 0.71 |

![error consistency 7B](results/qwen2.5-7b/figures/error_consistency.png)

* *Trial level.* Even with position-free word vectors of exactly the words in each prompt, and with the LLM's
  label bias removed, LLM errors coincide with the prototype rule's only slightly above chance (κ ≈ 0.08–0.18).
  The LLM's own consistency across label sets is κ ≈ 0.43–0.52 at m ≥ 5.
* *Item level.* A query word's geometric typicality (its leave-one-out prototype margin) predicts how often the
  LLM gets it right, within a task, with mean ρ = 0.06–0.32. This is positive in ~90% of tasks at m ≥ 5 but well
  below the LLM's own item reliability (ρ ≈ 0.5–0.7).
* Both item- and trial-level coupling grow with m and with scale.
* **Interpretation:** the LLM's readout and the prototype rule are sensitive to the same *task-level* geometry,
  but the LLM does not execute the prototype rule on these states trial by trial.

**(iv) Per-class asymmetry is not predicted.** The theory's predicted asymmetry, i.e. which category of a pair is
harder, correlates only r = 0.01–0.47 with the LLM's (`asymmetry.png`). It is unreliable at most m, even though
the LLM shows sizeable per-class asymmetries (differences up to ±0.3).

**(v) Which tasks does the theory get most wrong?** Residuals are LLM accuracy − theory at m_eff (Table H; mean ±
SEM over task×m). About 90% of task×m residuals lie within ±0.08, against a per-task LLM noise SE ≈ 0.03.

| task kind | 1.5B | 3B | 7B |
|:--|:--|:--|:--|
| property-tercile (e.g. small vs large vehicle) | **+0.026 ± 0.009** | **+0.029 ± 0.009** | **+0.025 ± 0.007** |
| WordNet sub-order (carnivore vs ungulate…) | +0.012 ± 0.008 | +0.001 ± 0.010 | **+0.025 ± 0.008** |
| nested sub-category vs rest | −0.000 ± 0.007 | +0.005 ± 0.008 | **+0.028 ± 0.007** |
| sibling | −0.001 ± 0.004 | −0.001 ± 0.004 | +0.003 ± 0.004 |
| associated categories | −0.005 ± 0.010 | −0.009 ± 0.010 | −0.013 ± 0.007 |
| cross-domain (easy) | −0.006 ± 0.003 | −0.009 ± 0.003 | **−0.021 ± 0.003** |

![failures 7B](results/qwen2.5-7b/figures/failures.png)

* **The LLM does better than its geometry implies on feature-based and fine-grained splits.** This holds for
  size, weight and pleasantness terciles in every model (light vs heavy tool, small vs large vehicle and container
  are among the most under-predicted tasks in all three), and for 7B also on fine taxonomic splits.
  * A plausible account: these distinctions live along *specific feature directions* of low variance relative to
    the rest of the word cloud. An isotropic Euclidean prototype under-weights them; the LLM's learned readout can
    pick them out.
* **The LLM does worse than its geometry implies** on semantically associated artifact pairs (clothing vs toy, toy
  vs sports equipment, tool vs hardware, musical instrument vs electronic device). For 7B it also does worse on
  some easy cross-domain pairs, which partly reflects ceiling effects.
* Residuals are essentially unrelated to word frequency or tokenization for 1.5B/3B (|ρ| ≤ 0.14). For 7B, tasks
  with more multi-token words are slightly under-predicted (ρ = 0.26).

### 3.6 Is it the LLM's *own* geometry?

![cross prediction](results/comparison/cross_prediction.png)

The figure shows theory predictions from each source's geometry (rows) against each target model's LLM accuracy
(columns).
* *Within the family:* geometry from any Qwen model predicts any Qwen model's behavior about equally well
  (non-control ρ 0.82–0.93). The diagonal is not special: the predictive geometry is *shared across the model
  family*, not idiosyncratic to the particular network.
* *External embeddings:* geometry from an external sentence-embedding model (all-MiniLM-L6-v2) predicts less well.
  The own-model advantage is Δρ = +0.04 to +0.14, significant for 10/12 (model, m) pairs
  (`own_vs_external_tests.csv`). The gap is larger within tiers (0.39–0.69 vs 0.57–0.83).
* So part of what the theory captures is generic semantic similarity, and part is geometry specific to (this
  family of) LLMs.

### 3.7 Controls

* **Random splits:** at chance for the LLM (0.49–0.52), theory (0.50–0.51), simulated learner (0.50–0.52),
  in-context prototype (0.49–0.52) and probe (0.51–0.54), at every m and model.
* **Label sets:** A/B and foo/bar task-difficulty profiles correlate r ≥ 0.90 for m ≥ 2. Correlations of theory
  with foo/bar accuracy are in `tables/correlations_foobar.csv` and `figures/corr_vs_layer_foobar.png`.
* **Frequency/tokenization:** see §3.3.
* **Theory variant:** unbiased SI.34 and plug-in Eq. 1 give the same ranks (§3.2).

## 4. Interpretation

1. **Success at the task level.** The geometric theory is a strong, a-priori quantitative predictor of which
   in-context categorization problems an LLM finds hard, from 1.5B to 7B. Its ingredients are measured from the
   model's representations alone, and the layer is chosen without looking at behavior. Most of this power comes
   from the separation of the category means relative to their spread. The remaining terms, chiefly the
   signal–noise overlap, and the H(SNR) functional form add measurable value that grows with scale.
2. **Not a literal mechanism.** The LLM is *not* a prototype learner in the trial-by-trial sense:
   * it learns from fewer effective examples, particularly at small m and small scale;
   * it relies on positional label heuristics at small m;
   * its individual errors are only weakly aligned with the prototype rule's;
   * it outperforms the isotropic prototype rule on feature-defined categories.

   A natural reading is that both the LLM's ICL readout and the prototype learner are limited by the same
   task-level geometric quantity, mean separation relative to within-class spread along the discriminating
   direction. The LLM's readout is anisotropic, noisier and format-dependent rather than a Euclidean
   nearest-prototype rule.
3. **Scale moves the LLM towards the ideal prototype learner on its own representations.** m_eff, within-tier
   correlation, trial- and item-level coupling and the prediction of learning-curve gains all increase from 1.5B to
   7B.

## 5. Limitations

* **One model family** (Qwen2.5 base, 1.5B–7B). Gated families could not be accessed, and cross-family
  generality is untested. The 7B model ran in fp16; the self-check deviation was 0.011 nats.
* **One prompt format**, two label sets, and concrete nouns only (THINGS). Categories are small (18–50 words);
  several natural categories have < 30 members.
* **Theory approximations.** The unbiased-geometry extension relies on an i.i.d./exchangeability assumption that
  word lists only approximate. The Gaussian approximation of the field h breaks down at very low manifold dimension
  (not the regime here: participation ratio D ≈ 60–110 at L*).
* **Representations.** Multi-token words use the last-token representation. In-prompt manifolds average a word's
  states over prompts from all tasks with the same m. The per-trial in-prompt states are recency-contaminated.
* **Correlational design.** Task difficulty, category coherence and semantic similarity are intertwined; the
  within-tier, partial and baseline analyses mitigate but do not remove this.
* **Descriptive parameters.** The m_eff fit is one free parameter per (model, m) and is descriptive, not
  predictive. Calibrated accuracy is a transductive correction using the 4 queries of each support block.
* **Measurement noise.** Per-task LLM accuracies have SE ≈ 0.03, and per-item accuracies rest on few trials,
  which caps item- and trial-level correlations (ceilings are reported alongside).

## 6. Open questions

* What readout does the LLM actually implement? Candidates: a learned anisotropic metric along task-relevant
  directions, which would explain the property-split advantage, or an attention-weighted exemplar rule. Fitting
  exemplar (GCM-style) and Mahalanobis-prototype models to the trial-level data is a direct next step.
* Do the positional heuristics (alternation vs recency) explain the remaining small-m inefficiency? Prompt
  designs that fix label order would test this.
* Does the scale trend continue (larger models, other families such as Llama, Gemma or OLMo), and do instruction-
  tuned models behave differently?
* Can the geometry be manipulated (e.g. projecting out the signal–noise overlap direction) to change ICL
  accuracy causally?
* Does the theory predict k-way in-context categorization (SI 3D of the paper)?

## 7. Reproducibility and file map

`README.md` gives one command per phase (`./run_all.sh` runs everything; seeds fixed).

* Per-model tables are in `results/<model>/tables/`: `correlations.csv`, `headline_correlations.csv`,
  `theory_vs_baselines_tests.csv`, `nested_regressions.csv`, `confounds.csv`, `residuals.csv`,
  `error_consistency.csv`, `static_trial_prototype.csv`, `item_level.csv`, `order_effects.csv`,
  `llm_task_accuracy.csv`, `merged.parquet`.
* Per-model figures are in `results/<model>/figures/`, and per-model numbers in `results/<model>/summary.json`.
* Cross-model results: `results/comparison/` (`headline_table.md`, `results_tables.md`, `cross_prediction.csv`,
  `own_vs_external_tests.csv`).
* Trial-level raw data: `results/<model>/behavior/trials_m*.parquet`, one row per prompt with log-probs and
  per-layer in-context prototype margins.
