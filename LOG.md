# Research log

Autonomous run; every judgment call is recorded here with its reasoning. Times are local (2026-10-15 onward).

## 0. Environment (checked first)

| Item | Value |
|---|---|
| Machine | Apple M3 Max, 14 CPU cores, 36 GB unified memory (no NVIDIA GPU / no CUDA) |
| Accelerator | PyTorch MPS backend (torch 2.14.1), bf16/fp16 matmul verified working |
| OS / Python | macOS 27.0.1; Python 3.12.11 in `.venv` (created with `uv`) |
| Libraries | transformers 5.20.0, numpy, scipy, pandas, pyarrow, scikit-learn, nltk (WordNet), wordfreq 3.1.1 |
| Disk | ~250 GB free |
| HuggingFace token | **none** (no `HF_TOKEN`, no cached token) → gated models (Llama, Gemma, Mistral) unavailable |

**Decision (models):** use the ungated Qwen2.5 *base* family, which spans scale within one tokenizer/architecture:
Qwen2.5-1.5B (pilot + main), Qwen2.5-3B, Qwen2.5-7B. Gemma-2-2B (suggested in the brief) is gated → substituted
by Qwen2.5-1.5B. 7B in fp16 is ~15 GB and fits in unified memory. No CUDA → no 8-bit bitsandbytes; we use bf16 on MPS.

## 1. Theory

* pnas.org and pmc.ncbi.nlm.nih.gov block automated fetching (reCAPTCHA). Full text obtained via the Europe PMC REST
  API (`/PMC9618072/fullTextXML`), SI PDF via Europe PMC `supplementaryFiles`, and the authors' code from
  github.com/bsorsch/geometry-fewshot-learning. There is no arXiv version (bioRxiv preprint 2021.03.21.436284).
* Main-text Eq. 1 and the full SI Eq. SI.34 transcribed into `theory.md`. I re-derived SI.34 for Gaussian manifolds
  with the quadratic-form identity (mean = c + tr AΣ, var = bᵀΣb + 2 tr(AΣ)²) and it matches the SI exactly.
* **Ambiguity resolved:** the authors' notebook (`Embeddings.ipynb` cell 68) writes one bias-variance term as
  (R_b²/R_a²)/D_a/(2m²); the SI text and my derivation give (R_b²/R_a²)²/D_b/(2m²). Followed SI + derivation.
* **Normalization:** R_a² = tr C_a (total variance = mean squared distance to centroid), consistent across main
  text (Methods K: R_i² /P are covariance eigenvalues; R² = mean of R_i² over the P singular values), SI and code.
* **Finite-P issue (important for words):** categories have only P ≈ 30–60 member words, while LLM hidden size is
  1.5–3.5k. First attempt: a "finite-population" Gaussian correction treating the P points as a Gaussian with the
  empirical covariance. Unit test **failed** (predicted variance 4.5× too large): the empirical covariance includes
  each point's self-overlap (Gram diagonal), which never contributes when distinct points are drawn. Replaced with a
  cleaner argument: if the P words are i.i.d. draws from a concept distribution, a random subset of m+1 distinct
  words is an i.i.d. draw from that distribution, so the right prediction is SI.34 evaluated at *unbiased estimates
  of the population geometry* (unbiased ‖Δx0‖², Srivastava-2005 unbiased tr Σ², bias-corrected ΔᵀCΔ, tr(S_aS_b)).
  Clipping individual unbiased terms at 0 introduced bias (23% negative at P=30) → not clipped; the total variance
  is floored at the dimension term instead.
* Unit tests (`pytest geometry`): 11 pass (Gram vs direct covariance, SI.34 moments exact on Gaussian Monte Carlo,
  unbiasedness of estimators, Eq. 1 formula, brute-force check of the Gram-based prototype learner, end-to-end).

### Gate: synthetic validation (`python -m geometry.validate_synthetic`, results/synthetic/)

* Fig. 2E–H sweeps (Gaussian manifolds, D=50, orthogonal subspaces): SI.34 matches the simulated prototype learner
  within ≤0.017 absolute error for signal, bias and signal–noise-overlap sweeps across m ∈ {1,2,5,10}. Eq. 1
  underestimates the error at m=1–2 by up to 0.08 (as the SI itself states: Eq. 1 "slightly underestimates" at m=1;
  authors use SI.34 for m ≤ 3). In the dimension sweep SI.34 deviates by up to 0.07 only at D ≲ 6, where the
  Gaussian approximation for h fails (the paper's theory is explicitly a high-D theory).
* 150 random Gaussian pairs (random spectra, D 5–120, radii, overlaps, separations): Pearson r(theory, sim) =
  0.993 / 0.995 / 0.997 / 0.998 (SI.34, m = 1/2/5/10), MAE 0.010–0.022; per-class (asymmetric) errors r ≥ 0.99.
  SI.34 slightly over-predicts error near chance (h non-Gaussian); Eq. 1's MAE is a bit lower there because its
  missing variance terms compensate.
* 120 finite populations (P ∈ {30, 60}, N = 512, sampling without replacement): unbiased-geometry SI.34
  r = 0.992–0.997, MAE 0.006–0.017; plug-in Eq. 1 r = 0.990–0.994 but with systematic under-prediction growing
  with m (plug-in signal is biased upward). **Gate passed.**
* **Decision (primary theory):** SI.34 with unbiased geometry estimates ("theory" in all headline results).
  The paper's Eq. 1 with the paper's plug-in estimator is reported alongside as "Eq. 1 (plug-in)".

## 2. Prior work

Background agent searched arXiv / Semantic Scholar / OpenReview → `prior_work.md`. Closest works spot-checked on the
arXiv API: Xiong, Ji-An, Wilson, Lee & Wei (arXiv:2605.28854, COLM 2026) compute Sorscher SNR on sentence
representations for ICL tasks defined by the model's own representation axes; Schrage, Irie & Sompolinsky
(NeurReps 2024) apply the theory to LLaMA-3 concept embeddings without testing ICL behavior. No work found that
tests the closed-form error prediction against LLM in-context categorization of natural concept categories.

## 3. Stimuli and tasks

* **Source decision:** WordNet hyponym closures (nltk) with frequency + dominant-sense filters were tried first and
  were too noisy for clean categories ("queen" → insect, "beef" → mammal, "tuna" → plant, fruit only 12 words).
  Switched to **THINGS** (Hebart et al. 2019; 1,854 concepts) with its 53 human-curated categories
  (`category53_long-format.tsv`) and THINGSplus property norms, downloaded from OSF (osf.io/jum2f) into `data/raw/`.
  WordNet (via the THINGS synset ids) is still used for sub-orders (carnivore/ungulate, hand tool).
* Word filters: single alphabetic word; not a THINGS homonym ("Number of word meanings in list" == 1, drops
  bat/calf/tank duplicates); wordfreq Zipf ≥ 2.0 (Zipf 2–2.5 words are familiar compounds such as "xylophone",
  "seesaw"). Result: 1,440 words, 1,136 with category labels (`data/concepts.csv`).
* Tasks (`data/tasks.json`, seed 0): 115 binary tasks — easy 36 (cross-domain: living/food/body/artifact), medium 35
  (within-domain siblings, e.g. mammal vs bird, fruit vs vegetable), hard 30 (WordNet sub-orders, nested
  sub-category vs rest, semantically associated categories, THINGSplus property-tercile splits such as large vs
  small mammals), control 14 (random halves within one category, or of the union of two categories).
  Words in both classes of a task are removed from both. Each side has 18–50 words (median 35; capped at 50 by
  seeded subsampling). The brief asked for 30+ per category "where possible"; several natural categories in THINGS
  (bird 27, sea animal 29, dessert 29, furniture 25) are smaller, so the minimum is 18 (enough for m = 10 shots + ≥ 8
  held-out queries). 1,002 distinct words are used.
* **Tokenization:** words always follow a space (" dog"); 53% are single tokens in the Qwen2.5 tokenizer, 47% are
  2–5 tokens. Multi-token words are represented by their **last token** (brief default). Prompts are assembled from
  token pieces; verified identical to tokenizing the full string for all 1,002 words. Fraction of multi-token
  words per task is used as a covariate.

## 4. Behavior + extraction implementation

* Prompt format (base model, no instruction): `Input: <word>\nLabel: <label>\n` per example, support examples in
  random order, query ends with `Label:`; score = log p(label token) at the next position, comparing only the two
  label tokens (" A"/" B" = ids 362/425; " foo"/" bar" = 15229/3619; all single tokens, asserted in code).
* Counterbalancing: every support set is run with both label assignments. Support/query draws depend only on
  (task, m, seed), so they are identical across label sets and models (paired comparisons).
* Per (task, m, label set): 24 support sets × 2 assignments × 4 queries (2 per class) = 192 prompts; with
  2 label sets and m ∈ {1,2,5,10}: 176,640 prompts per model.
* Speed: MPS throughput is compute-bound (~3k tok/s for 1.5B, independent of dtype). To make the sweep feasible
  the support block is run once with a KV cache and the 4 queries are appended (left-padded prefixes with explicit
  position ids; right-padded suffixes). **Self-check:** cached vs plain single-prompt forward give identical
  log-probs in float32 (max |Δ| = 0.0000); in bfloat16 they differ by up to 0.11 nats purely from rounding.
  **Decision:** float32 for 1.5B and 3B (only ~15% slower than bf16); 7B in float16 (fp32 does not fit in 36 GB),
  gated by the self-check with tolerance 0.08.
* In the same forward pass we record, at the last token of every word: (i) running per-word means of in-prompt
  hidden states (all layers, per m) → "in-prompt" manifolds; (ii) the per-trial **in-context prototype** decision:
  query state vs the means of the support words' states of each class, at every layer.
* Context-free representations: mean over 5 neutral templates ("The word is: {w}", "Here is a word: {w}",
  "Consider the following: {w}", "Next item on the list: {w}", "Input: {w}") of the last-token state.

## 5. Pilot (Qwen2.5-1.5B, 10 tasks: 3 easy, 3 medium, 2 hard, 2 control; m ∈ {1,5}; 12 support sets)

| tier | m=1 A/B | m=1 foo/bar | m=5 A/B | m=5 foo/bar |
|---|---|---|---|---|
| easy | 0.667 | 0.656 | 0.847 | 0.847 |
| medium | 0.601 | 0.562 | 0.778 | 0.778 |
| hard | 0.542 | 0.510 | 0.682 | 0.688 |
| control | 0.495 | 0.479 | 0.490 | 0.526 |

* **Self-check passed:** clearly above chance on easy tasks, at chance on controls, graded by tier.
* m=1 is hard for the model: only ~50% of next-token probability mass lies on the two labels (vs 99% at m=5) and
  there is a strong label preference (P(first label) = 0.25 for A/B at m=1). Counterbalancing makes this bias
  symmetric; a prompt-level calibrated accuracy (subtract the mean label logit over the 4 queries sharing a
  support block) is reported as a secondary metric.
* Example prompts saved to `results/example_prompts.txt`.
* Pilot correlations (10 tasks) between theory/simulation/LLM are all r ≈ 0.85–0.97 at every layer, including
  the embedding layer, and baselines are equally high. **Interpretation:** with tasks spanning easy → control, any
  measure of category coherence tracks behavior. The full analysis therefore adds within-tier correlations,
  non-control subsets and paired bootstrap tests against baselines; this headline-vs-within-tier distinction
  is essential to avoid over-claiming.
* Theory vs simulated prototype learner on the real LLM word manifolds: r ≈ 0.99–1.00 at all layers.

## 6. Analysis design decisions (fixed before looking at full results)

* Primary: in-prompt representations, SI.34 + unbiased geometry, raw A/B accuracy, Pearson & Spearman with 1,000
  task-bootstrap CIs.
* **Layer choice without behavioral data:** L* = layer maximising mean simulated-prototype accuracy (a property of
  the representations alone). The best-correlating layer is reported separately as post hoc, together with a
  split-half cross-validated estimate (choose the layer on half the tasks, evaluate on the other half).
* Baselines: centroid cosine distance (raw and centered by the global mean word vector), normalized centroid
  distance ‖Δx0‖²/mean(R²), 5-fold CV logistic-regression probe accuracy (C = 0.1, standardised). Theory vs
  baseline compared with paired bootstrap of Spearman-ρ differences.

## 7. Full runs

| model | dtype | self-check max Δlogp | behavior time | acc m=1/2/5/10 (all tasks, A/B+foo/bar) |
|---|---|---|---|---|
| Qwen2.5-1.5B | fp32 | 0.0000 | 40 min | 0.580 / 0.609 / 0.762 / 0.830 |
| Qwen2.5-3B | fp32 | 0.0000 | 92 min | 0.558 / 0.673 / 0.802 / 0.861 |
| Qwen2.5-7B | fp16 | 0.0111 (tol 0.08) | 2.6 h | 0.607 / 0.705 / 0.842 / 0.883 |

All layers were kept (no layer subsampling was needed). The in-prompt word-mean manifolds miss
16 / 6 / 1 / 0 words (m = 1/2/5/10, 1.5B) that never occurred in a prompt; those words are dropped from the
manifolds at that m.

## 8. Analysis log (1.5B, 3B) — investigations of surprising results

* **Theory vs simulation on real LLM manifolds:** r ≥ 0.97 at every layer; at L*, SI.34 + unbiased geometry has
  MAE 0.003–0.010. The paper's Eq. 1 with plug-in geometry systematically under-predicts error (MAE ≈ 0.025),
  consistent with the synthetic gate.
* **Pilot red flag resolved by design:** correlations of every predictor with the LLM are high across all tasks,
  largely because tiers differ. We therefore always report non-control and within-tier (tier-demeaned)
  correlations. Within-tier Spearman ρ(theory, LLM) at L* = 0.59–0.78 (1.5B) and 0.59–0.84 (3B).
* **The theory is not better than its own signal term.** It beats the linear probe (Δρ ≈ +0.15) and centered cosine
  distance (Δρ ≈ +0.13), with paired-bootstrap p < 0.002. It is statistically indistinguishable from the normalized
  centroid distance and the raw cosine distance. With signal partialled out, the other terms have weak effects in
  the predicted directions (overlap/signal partial ρ ≈ −0.1 to −0.26; dimension 0 to +0.18; SNR +0.13 to +0.19).
* **Absolute accuracy and the m-dependence fail at face value:** the LLM is far less accurate than the prototype
  learner at small m. *Effective-shots fit:* the theory at m_eff matches the LLM with RMSE ≈ 0.04–0.05.
  For 1.5B, m_eff = 0.24 / 0.27 / 1.1 / 2.3 at m = 1 / 2 / 5 / 10; for 3B, 0.31 / 0.70 / 2.2 / 5.0.
  After prompt-level label-bias calibration, m_eff is 0.6 / 1.4 / 3.4 / 5.9 (1.5B) and 1.3 / 2.5 / 6.9 / 11.5 (3B).
  The gain from m = 1 to m = 10 is predicted poorly across tasks (Spearman −0.22 for 1.5B, +0.34 for 3B).
* **Surprising result investigated — negative trial-level agreement for 3B at m = 1** (κ = −0.27 between LLM and
  the in-context prototype rule). Cause: two positional effects.
  1. In-prompt hidden states carry *recency contamination*: the query's state is closer to the most recent support
     word. The in-context prototype rule is 93% correct when the query's class equals the last example's class and
     46% otherwise.
  2. 3B has a strong *label-alternation* heuristic at m = 1: 93% correct when the query's class differs from the last
     example's class, 31% when it matches. 1.5B shows mild recency at m ≤ 2 and alternation at m ≥ 5.

  Prompt-level calibration removes the LLM effect entirely (e.g. 0.796 vs 0.776). Counterbalancing makes "query
  class = last class" exactly 50% of trials, so task-level accuracies are unbiased but noisier. Added
  `order_effects.png`.
* **Trial-level coupling is weak** even after controlling for the above. LLM vs prototype error consistency
  κ ≈ 0.05–0.17 (raw or calibrated LLM; in-prompt per-trial states or position-free word vectors of the same
  trial's words). The LLM's own A/B-vs-foo/bar consistency on identical draws is κ ≈ 0.43–0.52 at m ≥ 5
  (calibrated on both sides).
* **Item level:** a word's geometric typicality (leave-one-out prototype margin) predicts its LLM accuracy within a
  task with mean ρ = 0.06–0.22 (positive in ~90% of tasks at m ≥ 5). The LLM's own item consistency across label
  sets is ρ ≈ 0.6.
* **Failure analysis** (residual vs the m_eff-fitted theory; residuals are within ~2 SE of the per-task LLM noise
  floor, SE ≈ 0.034, for most tasks). The LLM does better than the theory on THINGSplus property splits
  (+0.026 ± 0.009; size/weight splits of vehicles, containers, tools). It does worse on functionally overlapping
  artifact siblings (clothing vs toy, toy vs sports equipment, tool vs hardware, dessert vs breakfast food).
  Residuals are unrelated to word frequency or multi-token fraction.
* **Confounds:** word frequency and tokenization correlate weakly with LLM accuracy (|ρ| ≤ 0.25); the partial
  correlation of theory with LLM controlling for them is unchanged (0.82 → 0.82).
* **Own vs other geometry:** external MiniLM geometry also predicts LLM difficulty (ρ ≈ 0.74–0.86). Own-model
  geometry is significantly better (Δρ = 0.06–0.14, p ≤ 0.024). The other Qwen model's geometry is equally good,
  so the predictive geometry is shared within the family rather than model-specific.
* Per-class asymmetry (which category of a pair is harder) is not predicted (r = 0.01–0.32).

## 9. 7B results and wrap-up

* 7B fp16 self-check passed (max |Δ log p| = 0.011 vs single-prompt forward). All analyses run on all three models.
* 7B confirms and strengthens the 1.5B/3B picture:
  * split-half CV r(theory, LLM) = 0.95; within-tier ρ = 0.73–0.83; partial r given tier = 0.74–0.91;
  * m_eff = 0.64 / 1.16 / 3.6 / 6.4 (calibrated 1.65 / 3.15 / 8.0 / 12.5);
  * the learning-curve gain is now predicted (ρ = 0.57);
  * signal–noise overlap has a clear independent effect (partial ρ = −0.43 at m = 5).
* 7B shows label alternation at m = 1 (92% vs 53%). Its in-prompt states are almost entirely recency-driven at
  m = 1 (per-trial prototype 99% vs 13%).
* **Decision:** headline figures use 7B (largest model). All per-model figures and tables are generated for every
  model, and the cross-model summary is in `results/comparison/`.
* The final chained job (compare_models + cross_prediction) was cut off by the session; both were re-run manually
  and completed.
* RESULTS.md numbers were generated from the result files (`results/comparison/results_tables.md`) and
  spot-checked against `summary.json`. Six claims were corrected after the check:
  * label mass at m = 1;
  * the residual–frequency correlation for 7B;
  * ΔR² from tier labels;
  * the participation-ratio range;
  * the confound example;
  * an unverified "label-set-consistent asymmetry" phrase (removed).

## 10. TF follow-ups after the midterm (`analysis/tf_followups.py`)

* **Same-examples comparison (TF request).** The prototype rule was run on exactly the support sets shown to the
  LLM (in-prompt word means at L*). The theory matches it closely: mean accuracies agree within 0.01, r = 0.94–0.98
  and MAE = 0.012–0.033 across tasks, for every model and m. The LLM is well below this rule at small m (e.g. 3B,
  m = 1: 0.62 vs 0.76), so the gap is a genuine mismatch between the LLM and the prototype rule, not a failure of the
  theory at small category sizes. The calibrated 3B/7B LLM matches or exceeds the rule.
* **Order-weighted prototype rule (TF suggestion).** Support example i gets weight
  1 + p·exp(−i/τ) + r·exp(−(n−1−i)/τ), with τ = 2 and p, r on a grid {0, 0.5, 1, 2, 4, 8}. A logistic readout
  (margin + label-token bias, optionally + last-example-label term) is fitted with 5-fold cross-validation over
  tasks, and scored on held-out agreement with the LLM's choice.
  * Order-weighting the examples helps only at m = 2 (3B 0.72 → 0.74, 7B 0.805 → 0.812). The fitted weights
    favor recent examples (r = 8, the grid edge).
  * A single "last example's label" term helps much more at small m (3B m = 1: 0.65 → 0.82; 7B m = 1: 0.69 → 0.76).
    Its sign is negative for 3B/7B (alternation: avoid repeating the last label) and positive for 1.5B (recency).
  * At m ≥ 5 none of the variants beats the plain prototype rule (86–94% agreement already).
  * **Interpretation:** the order bias acts mainly at the level of the answer label, not in how examples are
    weighted inside the prototype.

## 11. Final-report analyses after the interim TF feedback (`analysis/final_analyses.py`)

All checks use the in-prompt manifolds at L*; no LLM re-runs. Helper functions were validated against brute-force
computations before use: Ledoit–Wolf shrinkage (vs sklearn), Woodbury Mahalanobis (vs direct inverse) and whitening
(vs eigendecomposition), all to machine precision.

* **Distance vs Mahalanobis vs theory (TF request).** Spearman ρ with LLM accuracy, non-control tasks, mean over m
  (1.5B / 3B / 7B):
  * centroid distance: .861 / .885 / .877
  * projected Mahalanobis d′ (TF definition): .793 / .803 / .846
  * d′ with a cross-fitted direction: .844 / .874 / .883
  * full shrinkage Mahalanobis: .849 / .875 / .895
  * full theory: .864 / .895 / .885

  Within tier the theory is highest (.695 / .720 / .779 vs centroid .681 / .684 / .733).
* **Paired bootstrap.** The theory beats d′ significantly in 10/12 (model, m) cells. It is almost never
  significantly better than centroid distance (1/12) or full Mahalanobis (2/12).
* **Why plain d′ does worse.** It is mostly an estimation artifact: the direction is fit on the same words, and the
  variance along a single direction is noisy. Cross-fitting the direction recovers most of the gap.
* **Conclusion:** none of the "smarter" separations improves on plain distance for ranking tasks.
* **Quantitative (TF request).** Pooled over m, with group CV over tasks:
  * theory with a 2-parameter link: R² .80 / .86 / .88;
  * distance measures, even with an extra fitted log m term: .76–.86;
  * theory with zero parameters: −0.37 / 0.47 / 0.78. It improves strongly with scale, i.e. larger models approach
    the ideal prototype learner.

  Per m with the same link, the theory is best or tied in every cell (e.g. 7B m=10: .89 vs .84 distance).
* **Exemplar model (GCM) and whitened prototype.** Trial level, held-out over tasks, same readout as §10. Error
  consistency κ with the LLM, at m = 10 (1.5B / 3B / 7B):
  * prototype: .109 / .174 / .223
  * exemplar: .111 / .157 / .152
  * whitened prototype: .081 / .103 / .096
  * the LLM's own A/B vs foo/bar κ: .42 / .44 / .50
* **Fitted exemplar specificity.** c = 1–8, i.e. intermediate between prototype and nearest-neighbor. Despite
  that, the exemplar rule never beats the prototype rule by more than 0.002 in κ at m ≥ 2 (at m = 1 the two are identical). Whitening
  makes things worse.
* **Conclusion:** among simple readouts of the model's own space, the Euclidean prototype rule is closest to the
  LLM, but it explains well under half of the LLM's replicable trial-level errors.
* **Accounting for order bias (interim next step 1).** Adding the last-label term raises prototype–LLM κ at small m
  (3B m=1: .23 → .63; 7B m=1: .13 → .41). At m ≥ 5 it changes little.
* **Interpretation:** at small m the LLM's "extra" errors are largely the alternation bias. At large m the
  remaining disagreement is not order-driven.
