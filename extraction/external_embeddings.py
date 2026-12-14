"""External (non-LLM) word embeddings as a control: sentence-transformers/all-MiniLM-L6-v2, mean-pooled over the
word's tokens (the word alone as input). Tests whether *any* semantic embedding space yields the same predictive
power as the LLM's own representations.

Cache: cache/minilm/context_free/layer_0.npy + words.json  (same format as LLM context-free cache)
Run:   python -m extraction.external_embeddings
"""
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

NAME = "sentence-transformers/all-MiniLM-L6-v2"


@torch.no_grad()
def main():
    words = sorted({w for t in json.load(open("data/tasks.json")) for w in t["words_a"] + t["words_b"]})
    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModel.from_pretrained(NAME).eval()
    out = []
    for i in range(0, len(words), 128):
        b = tok(words[i : i + 128], padding=True, return_tensors="pt")
        h = model(**b).last_hidden_state
        mask = b.attention_mask[..., None].float()
        out.append(((h * mask).sum(1) / mask.sum(1)).numpy())
    X = np.concatenate(out)
    d = Path("cache/minilm/context_free")
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "layer_0.npy", X.astype(np.float16))
    json.dump(words, open(d / "words.json", "w"))
    print(f"saved {X.shape} to {d}")


if __name__ == "__main__":
    main()
