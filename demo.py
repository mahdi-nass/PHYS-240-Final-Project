"""Live demo of the project, for a short screen recording.

Runs Qwen2.5 on a few in-context categorization prompts and compares what it does with the geometric theory.

    python demo.py                 # Qwen2.5-3B, steps 2 and 3 (the video), pauses between steps
    python demo.py --steps 1,2,3,4 # all four steps
    python demo.py --model 7b      # or 1.5b / 3b / 7b
    python demo.py --no-pause      # run straight through

Steps
  1. One few-shot prompt and the model's probabilities for the two labels.
  2. Four tasks from easy to control: live accuracy next to the theory's prediction.
  3. The alternation bias: the same examples in two orders.
  4. The result across all 115 tasks, from the saved tables.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import warnings

# keep the terminal clean for recording
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from behavior.prompts import PromptBuilder, draw_support_sets
from extraction.model_utils import load_config, load_model

DEMO_TASKS = ["t018", "t042", "t071", "t101"]  # easy, medium, hard, control
DEMO_M = 5
N_SETS = 8  # support sets per task in step 2 (x 2 label assignments x 4 queries = 64 prompts)

BOLD, DIM, GREEN, RED, RESET = "\033[1m", "\033[2m", "\033[32m", "\033[31m", "\033[0m"


def header(text, pause):
    if pause:
        input(f"\n{DIM}[press Enter]{RESET}")
    print(f"\n{BOLD}{'=' * 78}\n{text}\n{'=' * 78}{RESET}")


class Runner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tok, self.model = load_model(cfg)
        self.pb = PromptBuilder(self.tok, cfg["behavior"])
        self.lab = {k: self.pb.label_id(v) for k, v in zip("AB", cfg["behavior"]["labelsets"]["AB"])}

    @torch.no_grad()
    def p_a(self, support, query, labels):
        """Probability of label A (renormalized over A and B) for one prompt; labels maps class -> 'A'/'B'."""
        lab_ids = {c: self.lab[l] for c, l in labels.items()}
        pre, _ = self.pb.prefix(support, lab_ids)
        suf, _ = self.pb.suffix(query)
        x = torch.tensor([pre + suf], device=self.model.device)
        logits = self.model(x).logits[0, -1].float()
        la, lb = logits[self.lab["A"]].item(), logits[self.lab["B"]].item()
        return 1 / (1 + math.exp(lb - la))

    def text(self, support, query, labels):
        lab_ids = {c: self.lab[l] for c, l in labels.items()}
        pre, _ = self.pb.prefix(support, lab_ids)
        suf, _ = self.pb.suffix(query)
        return self.tok.decode(pre + suf)


def step1(r, tasks, pause):
    header("One few-shot prompt", pause)
    t = tasks["t018"]
    print(f"Task: {t['a']} (A) vs {t['b']} (B). Two examples per category, then a new word.\n")
    support = [("otter", "a"), ("violin", "b"), ("hyena", "a"), ("trumpet", "b")]
    labels = {"a": "A", "b": "B"}
    print(DIM + r.text(support, "manatee", labels) + RESET)
    pa = r.p_a(support, "manatee", labels)
    print(f"  -> P(A) = {pa:.2f}   P(B) = {1 - pa:.2f}")


def step2(r, tasks, saved, lstar, pause):
    header(f"Easy to control: live accuracy vs the theory ({DEMO_M} examples per category)", pause)
    print(f"{'task':<44}{'tier':<9}{'theory':>8}{'LLM now':>10}{'LLM saved':>11}")
    print(f"{DIM}{'':<53}{'(64 prompts)':>18}{'(192)':>10}{RESET}")
    for tid in DEMO_TASKS:
        t = tasks[tid]
        sets = draw_support_sets(t, DEMO_M, N_SETS, r.cfg["behavior"]["queries_per_class"], r.cfg["seed"])
        correct = []
        for s in sets:
            for labels in ({"a": "A", "b": "B"}, {"a": "B", "b": "A"}):
                for q, c in s.queries:
                    pa = r.p_a(s.support, q, labels)
                    correct.append((pa > 0.5) == (labels[c] == "A"))
        row = saved[(saved.task_id == tid) & (saved.m == DEMO_M)].iloc[0]
        name = (t["a"].replace(" random half 1", "") + ", two random halves") if t["tier"] == "control" \
            else f"{t['a']} vs {t['b']}"
        print(f"{name:<44}{t['tier']:<9}{row.theory_acc:>8.2f}{np.mean(correct):>10.2f}{row.llm_acc:>11.2f}")
    print(f"\n{DIM}theory = Sorscher et al. SI.34 from the model's own word representations (layer {lstar}).{RESET}")


def step3(r, tasks, pause):
    header("The alternation bias (one example per category)", pause)
    t = tasks["t018"]
    labels = {"a": "A", "b": "B"}
    sets = draw_support_sets(t, 1, 24, r.cfg["behavior"]["queries_per_class"], r.cfg["seed"])
    same, diff, flips = [], [], []
    for s in sets:
        (wa, _), (wb, _) = sorted(s.support, key=lambda x: x[1])
        for q, c in s.queries:
            for order in ([(wa, "a"), (wb, "b")], [(wb, "b"), (wa, "a")]):
                pa = r.p_a(order, q, labels)
                ok = (pa > 0.5) == (c == "a")
                (same if order[-1][1] == c else diff).append(ok)
            if c == "a":
                flips.append((abs(r.p_a([(wb, "b"), (wa, "a")], q, labels) - r.p_a([(wa, "a"), (wb, "b")], q, labels)),
                              wa, wb, q))
    _, wa, wb, q = max(flips)
    print(f"Same two examples, same query '{q}' (a {t['a']}, so the answer is A). Only the order changes.\n")
    for order in ([(wa, "a"), (wb, "b")], [(wb, "b"), (wa, "a")]):
        pa = r.p_a(order, q, labels)
        print(DIM + r.text(order, q, labels) + RESET)
        verdict = f"{GREEN}correct{RESET}" if pa > 0.5 else f"{RED}wrong{RESET}"
        print(f"  -> P(A) = {pa:.2f}  ({verdict}; last example's label was {labels[order[-1][1]]})\n")
    print(f"Over {len(same) + len(diff)} prompts from this task:")
    print(f"  answer differs from the last label: {np.mean(diff):.0%} correct")
    print(f"  answer equals the last label:       {np.mean(same):.0%} correct")


def step4(saved, lstar, pause):
    header("Across all 115 tasks (saved results)", pause)
    print(f"{'m':>3}{'Spearman rho, theory vs LLM (101 non-control tasks)':>56}")
    for m in [1, 2, 5, 10]:
        d = saved[(saved.m == m) & (saved.tier != "control")]
        print(f"{m:>3}{spearmanr(d.theory_acc, d.llm_acc)[0]:>56.2f}")
    ctl = saved[saved.tier == "control"].llm_acc.mean()
    print(f"\nRandom-split controls: mean LLM accuracy {ctl:.2f} (chance is 0.50).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="3b", choices=["1.5b", "3b", "7b"])
    ap.add_argument("--no-pause", action="store_true")
    ap.add_argument("--steps", default="2,3", help="comma-separated steps to run, e.g. 1,2,3,4")
    a = ap.parse_args()
    pause = not a.no_pause

    cfg = load_config(f"config/qwen2.5-{a.model}.yaml")
    tasks = {t["id"]: t for t in json.load(open(cfg["tasks_file"]))}
    summ = json.load(open(f"results/{cfg['model_tag']}/summary.json"))
    lstar = summ["layers_selected"]["ip"]["apriori"]
    merged = pd.read_parquet(f"results/{cfg['model_tag']}/tables/merged.parquet")
    saved = merged[(merged.rep == "ip") & (merged.layer == lstar)]

    print(f"Loading {cfg['model_name']} ...")
    r = Runner(cfg)
    steps = [int(s) for s in a.steps.split(",")]
    for i, s in enumerate(steps):
        p = pause and i > 0
        if s == 1:
            step1(r, tasks, pause=p)
        elif s == 2:
            step2(r, tasks, saved, lstar, p)
        elif s == 3:
            step3(r, tasks, p)
        elif s == 4:
            step4(saved, lstar, p)
    print()


if __name__ == "__main__":
    main()
