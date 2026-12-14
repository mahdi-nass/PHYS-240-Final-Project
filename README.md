# Does representational geometry predict LLM in-context few-shot categorization?

PHYS 240 / NEURO 240 final project. It tests whether the closed-form few-shot theory of Sorscher, Ganguli &
Sompolinsky (PNAS 2022), computed from an LLM's *own* word representations, predicts the LLM's in-context
categorization accuracy across 115 binary category tasks. The study runs on three base models (Qwen2.5-1.5B/3B/7B)
with m ∈ {1, 2, 5, 10} shots, and compares (a) the theory, (b) a simulated prototype learner on the same
representations, and (c) the LLM's behavior.

* The final report (NeurIPS format) is submitted separately and is not part of this repository.
* Findings, figures and limitations: [RESULTS.md](RESULTS.md)
* The theory, every symbol, and how each is computed: [theory.md](theory.md)
* Related work and positioning: [prior_work.md](prior_work.md)
* Every decision, self-check and deviation, in order: [LOG.md](LOG.md)

## Layout

```
config/       YAML configs (base.yaml + one per model; pilot.yaml)
data/         build_concepts.py, build_tasks.py, raw THINGS files (data/raw), concepts.csv, tasks.json
geometry/     theory.py (SNR / error formulae, geometry estimators), prototype.py (simulated learner),
              test_theory.py (unit tests), validate_synthetic.py (validation gate)
extraction/   model_utils.py, context_free.py (template-based word representations),
              external_embeddings.py (MiniLM control)
behavior/     prompts.py, run_behavior.py (few-shot prompts, label log-probs, in-prompt states, in-context prototype)
analysis/     compute_geometry.py (theory, simulated learner, baselines per task), analyze.py (per-model analysis),
              compare_models.py, cross_prediction.py (own vs other models' geometry), stats.py (bootstrap tools),
              tf_followups.py (same-examples prototype rule; order-weighted prototype rule),
              final_analyses.py (centroid vs Mahalanobis vs theory; exemplar and whitened-prototype rules),
              paper_figures.py (all report figures at print size)
results/      synthetic/, pilot/, qwen2.5-{1.5b,3b,7b}/{figures,tables,summary.json}, comparison/, paper/,
              example_prompts.txt
cache/        activation cache (not versioned): cache/<model>/{context_free,in_prompt/m<m>}/layer_<L>.npy
```

## Setup

Tested on macOS with an Apple M3 Max (36 GB, PyTorch MPS backend) and Python 3.12.

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch transformers accelerate numpy scipy pandas pyarrow matplotlib seaborn scikit-learn \
               pyyaml nltk wordfreq pytest tqdm safetensors tabulate pypdf
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

The models are ungated HuggingFace checkpoints (`Qwen/Qwen2.5-1.5B`, `-3B`, `-7B`) and download on first use.
On a CUDA machine, set `device: cuda` in `config/base.yaml`.

## Demo

`python demo.py` runs a short live demo on Qwen2.5-3B (about a minute on an M3 Max, pausing between steps;
`--no-pause` runs straight through, `--model 7b` switches models). It shows live accuracy on four tasks next to the
theory's prediction, then the alternation bias. `--steps 1,2,3,4` adds one example prompt and the theory--LLM
correlation across all tasks.

## Reproduce

`./run_all.sh` runs everything. Every phase also has its own entry point. All randomness is seeded
(`seed: 0` in `config/base.yaml`). Support/query draws depend only on (task, m, seed), so they are identical
across models and label sets.

| Phase | Command | Output |
|---|---|---|
| 1. Theory tests | `python -m pytest geometry -q` | 11 unit tests |
| 1. Validation gate | `python -m geometry.validate_synthetic` | `results/synthetic/*.png`, `summary.json` |
| 2. Stimuli | `python -m data.build_concepts && python -m data.build_tasks` | `data/concepts.csv`, `data/tasks.json` |
| 3. Pilot | `python -m behavior.run_behavior --config config/pilot.yaml [--selfcheck]` | `results/pilot/` |
| 4. Behavior + in-prompt states | `python -m behavior.run_behavior --config config/<model>.yaml` | `results/<model>/behavior/trials_m*.parquet`, `cache/<model>/in_prompt/` |
| 4. Context-free states | `python -m extraction.context_free --config config/<model>.yaml` | `cache/<model>/context_free/` |
| 5. Geometry / theory / simulation / baselines | `python -m analysis.compute_geometry --config config/<model>.yaml` | `results/<model>/geometry.parquet` |
| 5. Analysis + figures | `python -m analysis.analyze --config config/<model>.yaml` | `results/<model>/{figures,tables,summary.json}` |
| 5. Cross-model | `python -m analysis.compare_models --configs config/qwen2.5-*.yaml` | `results/comparison/` |
| 5. External-embedding control | `python -m extraction.external_embeddings && python -m analysis.cross_prediction --configs config/qwen2.5-*.yaml` | `results/comparison/cross_prediction.*`, `own_vs_external_tests.csv` |
| 6. Same-examples and order-weighted rules | `python -m analysis.tf_followups --configs config/qwen2.5-*.yaml` | `results/comparison/tf_*.csv` |
| 6. Distance vs Mahalanobis vs theory; exemplar and whitened rules | `python -m analysis.final_analyses --configs config/qwen2.5-*.yaml` | `results/comparison/final_*.csv` |
| 7. Report figures | `python -m analysis.paper_figures` | `report/final/figures/*.pdf` |

`./run_model.sh config/<model>.yaml` runs phase 4 for one model, starting with the cached-vs-full forward self-check.

Approximate runtimes on the M3 Max: behavior takes 40 min for 1.5B (fp32), 92 min for 3B (fp32) and
2.6 h for 7B (fp16). Geometry takes about 1–3 min per model on CPU, and analysis about 1 min. Phase 6 takes
about 5 min in total, and phase 7 about 3 min (it re-runs the synthetic sweeps once).
