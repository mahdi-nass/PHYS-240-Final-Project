"""Config loading, model loading and tokenization helpers shared by extraction and behavior code."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str) -> dict:
    base = yaml.safe_load(open("config/base.yaml"))
    cfg = _merge(base, yaml.safe_load(open(path)) or {})
    # top-level convenience overrides for behavior keys
    for k in ("prefix_batch", "n_support_sets"):
        if k in cfg:
            cfg["behavior"][k] = cfg[k]
    return cfg


def load_model(cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype=DTYPES[cfg["dtype"]],
                                                 attn_implementation="sdpa")
    model = model.to(cfg["device"]).eval()
    return tok, model


def n_hidden(model) -> int:
    return model.config.num_hidden_layers + 1  # embeddings + each block output


def layer_indices(cfg, model) -> list[int]:
    if cfg["layers"] == "all":
        return list(range(n_hidden(model)))
    return [int(x) for x in cfg["layers"]]


def ids(tok, s: str) -> list[int]:
    return tok(s, add_special_tokens=False).input_ids


def load_tasks(cfg) -> list[dict]:
    tasks = json.load(open(cfg["tasks_file"]))
    if cfg.get("pilot_tasks"):
        # pilot: a fixed mix of tiers (easy, medium, hard, control)
        by_tier = {}
        for t in tasks:
            by_tier.setdefault(t["tier"], []).append(t)
        rng = np.random.default_rng(cfg["seed"])
        pick = []
        for tier, n in [("easy", 3), ("medium", 3), ("hard", 2), ("control", 2)]:
            pick += [by_tier[tier][i] for i in sorted(rng.choice(len(by_tier[tier]), n, replace=False))]
        tasks = pick[: cfg["pilot_tasks"]]
    return tasks


def task_words(tasks) -> list[str]:
    return sorted({w for t in tasks for w in t["words_a"] + t["words_b"]})


def out_dir(cfg, kind="results") -> Path:
    p = Path(cfg[f"{kind}_dir"]) / cfg["model_tag"]
    p.mkdir(parents=True, exist_ok=True)
    return p
