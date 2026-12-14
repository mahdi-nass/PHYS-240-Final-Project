"""Few-shot prompt construction (deterministic, identical across models and label sets).

Prompt (m = 2 shown, labels A/B):
    Input: dog
    Label: A
    Input: tree
    Label: B
    Input: cat
    Label: A
    Input: fern
    Label: B
    Input: bat
    Label:                <- compare log p(" A") vs log p(" B") for the next token

Prompts are assembled from token pieces so that every word's token span is known exactly; this was checked
to equal the tokenisation of the full string for all words (LOG.md).
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

from extraction.model_utils import ids


@dataclass
class SupportSet:
    task_id: str
    m: int
    set_idx: int
    support: list  # [(word, cls)] in prompt order, cls in {'a','b'}
    queries: list  # [(word, cls)]


def draw_support_sets(task: dict, m: int, n_sets: int, q_per_class: int, seed: int) -> list[SupportSet]:
    """Support/query draws depend only on (task, m, seed) -> identical across label sets and models."""
    rng = np.random.default_rng([seed, zlib.crc32(f"{task['id']}|{m}".encode())])
    wa, wb = list(task["words_a"]), list(task["words_b"])
    sets = []
    for s in range(n_sets):
        ia = rng.permutation(len(wa))
        ib = rng.permutation(len(wb))
        sup = [(wa[i], "a") for i in ia[:m]] + [(wb[i], "b") for i in ib[:m]]
        sup = [sup[i] for i in rng.permutation(len(sup))]
        qs = [(wa[i], "a") for i in ia[m : m + q_per_class]] + [(wb[i], "b") for i in ib[m : m + q_per_class]]
        sets.append(SupportSet(task["id"], m, s, sup, qs))
    return sets


class PromptBuilder:
    def __init__(self, tok, cfg_behavior: dict):
        self.tok = tok
        self.p_in = ids(tok, cfg_behavior["input_prefix"])
        self.p_lab = ids(tok, cfg_behavior["label_prefix"])
        self.sep = ids(tok, cfg_behavior["example_sep"])
        self._wcache = {}

    def word(self, w):
        if w not in self._wcache:
            self._wcache[w] = ids(self.tok, " " + w)
        return self._wcache[w]

    def label_id(self, label: str) -> int:
        t = ids(self.tok, label)
        assert len(t) == 1, f"label {label!r} is not a single token: {t}"
        return t[0]

    def prefix(self, support, labels: dict) -> tuple[list[int], list[int]]:
        """Token ids of the support block and the position of each support word's last token."""
        toks, pos = [], []
        for w, c in support:
            toks += self.p_in + self.word(w)
            pos.append(len(toks) - 1)
            toks += self.p_lab + [labels[c]] + self.sep
        return toks, pos

    def suffix(self, query: str) -> tuple[list[int], int]:
        toks = self.p_in + self.word(query)
        pos = len(toks) - 1
        return toks + self.p_lab, pos
