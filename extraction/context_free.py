"""Context-free word representations: last token of the word in several neutral templates, all layers.

The word always follows a space (" dog"), exactly as in the few-shot prompts ("Input: dog"), so the word's
token sequence is identical in both settings. Representation = mean over templates of the residual-stream
hidden state at the word's last token.

Cache: cache/<model_tag>/context_free/layer_<L>.npy  (n_words x d, float16) + words.json
Run:   python -m extraction.context_free --config config/qwen2.5-1.5b.yaml
"""
import argparse
import json

import numpy as np
import torch
from tqdm import tqdm

from extraction.model_utils import (ids, layer_indices, load_config, load_model, load_tasks, out_dir,
                                    task_words)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    cdir = out_dir(cfg, "cache") / "context_free"
    words = task_words(load_tasks(cfg))
    if (cdir / "words.json").exists() and json.load(open(cdir / "words.json")) == words:
        print("context-free cache exists; skipping")
        return
    cdir.mkdir(parents=True, exist_ok=True)
    tok, model = load_model(cfg)
    layers = layer_indices(cfg, model)
    templates = cfg["context_free"]["templates"]
    d = model.config.hidden_size
    acc = torch.zeros(len(words), len(layers), d, dtype=torch.float32, device=cfg["device"])
    pad = tok.pad_token_id
    for tpl in templates:
        pre, post = tpl.split("{w}")
        assert post == "", "word must end the template"
        seqs = [ids(tok, pre.rstrip(" ")) + ids(tok, " " + w) for w in words]
        bs = cfg["context_free"]["batch_size"]
        for i in tqdm(range(0, len(words), bs), desc=tpl):
            batch = seqs[i : i + bs]
            T = max(map(len, batch))
            x = torch.full((len(batch), T), pad, dtype=torch.long)
            att = torch.zeros((len(batch), T), dtype=torch.long)
            for j, s in enumerate(batch):  # right padding; read the last real token
                x[j, : len(s)] = torch.tensor(s)
                att[j, : len(s)] = 1
            out = model(input_ids=x.to(cfg["device"]), attention_mask=att.to(cfg["device"]),
                        output_hidden_states=True, logits_to_keep=1)
            last = torch.tensor([len(s) - 1 for s in batch], device=cfg["device"])
            hs = torch.stack([out.hidden_states[L] for L in layers], 1)  # B x nL x T x d
            acc[i : i + len(batch)] += hs[torch.arange(len(batch)), :, last].float()
    acc /= len(templates)
    acc = acc.cpu().numpy()
    for k, L in enumerate(layers):
        np.save(cdir / f"layer_{L}.npy", acc[:, k].astype(np.float16))
    json.dump(words, open(cdir / "words.json", "w"))
    print(f"saved {len(words)} words x {len(layers)} layers to {cdir}")


if __name__ == "__main__":
    main()
