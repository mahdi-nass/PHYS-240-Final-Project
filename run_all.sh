#!/usr/bin/env bash
# Reproduce the whole project end to end (fixed seeds everywhere; seed = 0 in config/base.yaml).
# Expected runtime on an Apple M3 Max (MPS): ~1 h (1.5B) + ~2 h (3B) + ~4 h (7B) for behavior,
# a few minutes per model for geometry/analysis.
set -euo pipefail
source .venv/bin/activate

# Phase 1 — theory: unit tests + synthetic validation gate
python -m pytest geometry -q
python -m geometry.validate_synthetic

# Phase 2 — stimuli and tasks (THINGS raw files are in data/raw/)
python -m data.build_concepts
python -m data.build_tasks

# Phase 3 — pilot (self-checks; results/pilot/)
python -m behavior.run_behavior --config config/pilot.yaml --selfcheck
python -m behavior.run_behavior --config config/pilot.yaml
python -m extraction.context_free --config config/pilot.yaml

# Phase 4 — behavior + in-prompt extraction + context-free extraction for each model
for M in qwen2.5-1.5b qwen2.5-3b qwen2.5-7b; do
  ./run_model.sh config/$M.yaml
done

# Phase 5 — geometry, theory, simulated prototype learner, baselines; analysis and figures
for M in pilot qwen2.5-1.5b qwen2.5-3b qwen2.5-7b; do
  python -m analysis.compute_geometry --config config/$M.yaml
  python -m analysis.analyze --config config/$M.yaml
done
python -m analysis.compare_models --configs config/qwen2.5-1.5b.yaml config/qwen2.5-3b.yaml config/qwen2.5-7b.yaml
# external-embedding control (MiniLM) and cross-model prediction
python -m extraction.external_embeddings
python -m analysis.cross_prediction --configs config/qwen2.5-1.5b.yaml config/qwen2.5-3b.yaml config/qwen2.5-7b.yaml
# Phase 6 — follow-up analyses for the final report
python -m analysis.tf_followups --configs config/qwen2.5-1.5b.yaml config/qwen2.5-3b.yaml config/qwen2.5-7b.yaml
python -m analysis.final_analyses --configs config/qwen2.5-1.5b.yaml config/qwen2.5-3b.yaml config/qwen2.5-7b.yaml
# Phase 7 — report figures (written to report/final/figures/)
python -m analysis.paper_figures
