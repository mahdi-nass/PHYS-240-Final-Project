#!/usr/bin/env bash
# Phase 3-4 for one model: self-check, behavior + in-prompt extraction, context-free extraction.
# Usage: ./run_model.sh config/qwen2.5-1.5b.yaml
set -euo pipefail
CFG=$1
source .venv/bin/activate
python -m behavior.run_behavior --config "$CFG" --selfcheck
python -m behavior.run_behavior --config "$CFG"
python -m extraction.context_free --config "$CFG"
