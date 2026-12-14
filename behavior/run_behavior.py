"""Run the few-shot categorization experiment and extract in-prompt representations in the same pass.

For each (m, task, label set, support set) and both label assignments (counterbalancing), the support
block is run once with a KV cache and 2*q queries are appended to it. We record:
  * behavior: log p(correct label) and log p(incorrect label) at the answer position (next token after
    "Label:"), and the probability mass on the two labels;
  * in-context prototype learner: at every layer, the margin ||q - p_other||^2 - ||q - p_own||^2 where p_* are
    means of the *in-prompt* hidden states of the support words of each class and q is the query's in-prompt
    state (last token of each word). margin > 0 <=> the prototype rule on the LLM's own in-context states
    answers correctly;
  * in-prompt word representations: running sums of each word's in-prompt hidden state (all layers), per m.

Outputs:
  results/<tag>/behavior/trials_m<m>.parquet         one row per prompt
  cache/<tag>/in_prompt/m<m>/layer_<L>.npy           mean in-prompt state per word (float16), + counts.npy
Run: python -m behavior.run_behavior --config config/qwen2.5-1.5b.yaml [--selfcheck]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from behavior.prompts import PromptBuilder, draw_support_sets
from extraction.model_utils import layer_indices, load_config, load_model, load_tasks, out_dir, task_words


def left_pad(seqs, pad_id, device):
    T = max(map(len, seqs))
    x = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, T - len(s):] = torch.tensor(s)
        att[i, T - len(s):] = 1
    pos = (att.cumsum(1) - 1).clamp(min=0)
    return x.to(device), att.to(device), pos.to(device), T


def right_pad(seqs, pad_id, device):
    T = max(map(len, seqs))
    x = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s)
        att[i, : len(s)] = 1
    return x.to(device), att.to(device), T


class Runner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.bcfg = cfg["behavior"]
        self.dev = cfg["device"]
        self.tok, self.model = load_model(cfg)
        self.layers = layer_indices(cfg, self.model)
        self.pb = PromptBuilder(self.tok, self.bcfg)
        self.pad = self.tok.pad_token_id

    @torch.no_grad()
    def run_batch(self, items, acc=None, cnt=None, widx=None):
        """items: list of dicts with keys prefix, sup_pos, sup_cls, sup_words, queries=[(suffix, qpos, qcls, qword)],
        lab_own/lab_other per query. Returns list of per-query result dicts."""
        dev, L = self.dev, self.layers
        Q = len(items[0]["queries"])
        x, att, pos, Tp = left_pad([it["prefix"] for it in items], self.pad, dev)
        out = self.model(input_ids=x, attention_mask=att, position_ids=pos, use_cache=True,
                         output_hidden_states=True, logits_to_keep=1)
        cache = out.past_key_values
        hs = torch.stack([out.hidden_states[l] for l in L], 1)  # B x nL x Tp x d
        B = len(items)
        plen = att.sum(1)  # real prefix lengths
        # support states: per item, (2m) x nL x d
        sup_states = []
        for b, it in enumerate(items):
            p = torch.tensor(it["sup_pos"], device=dev) + (Tp - plen[b])
            sup_states.append(hs[b][:, p].transpose(0, 1).float())  # 2m x nL x d
        del hs, out
        # suffixes
        cache.batch_repeat_interleave(Q)
        suf = [q["suffix"] for it in items for q in it["queries"]]
        sx, satt, Ts = right_pad(suf, self.pad, dev)
        full_att = torch.cat([att.repeat_interleave(Q, 0), satt], 1)
        spos = plen.repeat_interleave(Q)[:, None] + torch.arange(Ts, device=dev)[None]
        sout = self.model(input_ids=sx, attention_mask=full_att, position_ids=spos, past_key_values=cache,
                          output_hidden_states=True)
        last = satt.sum(1) - 1
        logits = sout.logits[torch.arange(B * Q, device=dev), last].float()
        logp = torch.log_softmax(logits, -1)
        qhs = torch.stack([sout.hidden_states[l] for l in L], 1)  # BQ x nL x Ts x d
        qpos = torch.tensor([q["qpos"] for it in items for q in it["queries"]], device=dev)
        q_states = qhs[torch.arange(B * Q, device=dev), :, qpos].float()  # BQ x nL x d
        del qhs, sout, cache

        results = []
        for b, it in enumerate(items):
            S = sup_states[b]
            cls = np.array(it["sup_cls"])
            pa = S[torch.tensor(cls == "a", device=dev)].mean(0)  # nL x d
            pbb = S[torch.tensor(cls == "b", device=dev)].mean(0)
            if acc is not None:
                for w, s in zip(it["sup_words"], S):
                    acc[widx[w]] += s
                    cnt[widx[w]] += 1
            for j, q in enumerate(it["queries"]):
                r = b * Q + j
                qs = q_states[r]
                da, db = ((qs - pa) ** 2).sum(-1), ((qs - pbb) ** 2).sum(-1)
                margin = (db - da) if q["qcls"] == "a" else (da - db)
                if acc is not None:
                    acc[widx[q["qword"]]] += qs
                    cnt[widx[q["qword"]]] += 1
                lo, li = logp[r, q["lab_own"]].item(), logp[r, q["lab_other"]].item()
                results.append(dict(logp_correct=lo, logp_incorrect=li, pmass=float(np.exp(lo) + np.exp(li)),
                                    proto_margin=margin.cpu().numpy().astype(np.float32)))
        return results

    def build_items(self, sset, labels, swap):
        """labels: (label0_id, label1_id). swap=0: class a -> label0; swap=1: class a -> label1."""
        lab = {"a": labels[swap], "b": labels[1 - swap]}
        prefix, sup_pos = self.pb.prefix(sset.support, lab)
        queries = []
        for w, c in sset.queries:
            suffix, qpos = self.pb.suffix(w)
            queries.append(dict(suffix=suffix, qpos=qpos, qcls=c, qword=w, lab_own=lab[c],
                                lab_other=lab["b" if c == "a" else "a"]))
        return dict(prefix=prefix, sup_pos=sup_pos, sup_cls=[c for _, c in sset.support],
                    sup_words=[w for w, _ in sset.support], queries=queries)

    @torch.no_grad()
    def selfcheck(self, tasks, n=6):
        """Compare cached-prefix results to plain single-prompt forwards; print example prompts."""
        lines = []
        task = tasks[0]
        labels = tuple(self.pb.label_id(l) for l in self.bcfg["labelsets"]["AB"])
        maxdiff = 0.0
        for m in (1, 5):
            sset = draw_support_sets(task, m, 2, self.bcfg["queries_per_class"], self.cfg["seed"])
            items = [self.build_items(s, labels, 0) for s in sset] + [self.build_items(sset[0], labels, 1)]
            res = self.run_batch(items)
            k = 0
            for it in items:
                for q in it["queries"]:
                    full = it["prefix"] + q["suffix"]
                    xx = torch.tensor([full], device=self.dev)
                    lp = torch.log_softmax(self.model(input_ids=xx).logits[0, -1].float(), -1)
                    d = abs(lp[q["lab_own"]].item() - res[k]["logp_correct"])
                    maxdiff = max(maxdiff, d)
                    if len(lines) < n:
                        txt = self.tok.decode(full)
                        lines.append(f"### task={task['id']} ({task['a']} vs {task['b']}), m={m}, query={q['qword']} "
                                     f"(class {q['qcls']}), correct={self.tok.decode([q['lab_own']])!r}\n"
                                     f"--- prompt ---\n{txt}\n--- logp correct (cached / full) = "
                                     f"{res[k]['logp_correct']:.3f} / {lp[q['lab_own']].item():.3f}; "
                                     f"logp incorrect = {res[k]['logp_incorrect']:.3f}; label mass = {res[k]['pmass']:.3f}\n")
                    k += 1
        print(f"selfcheck: max |logp(cached) - logp(full)| = {maxdiff:.4f}")
        return maxdiff, lines

    def run(self, tasks, resume=True):
        cfg, b = self.cfg, self.bcfg
        rdir = out_dir(cfg) / "behavior"
        rdir.mkdir(parents=True, exist_ok=True)
        cdir = out_dir(cfg, "cache") / "in_prompt"
        words = task_words(tasks)
        widx = {w: i for i, w in enumerate(words)}
        d = self.model.config.hidden_size
        lsets = {k: tuple(self.pb.label_id(l) for l in v) for k, v in b["labelsets"].items()}
        for m in b["ms"]:
            fout = rdir / f"trials_m{m}.parquet"
            mdir = cdir / f"m{m}"
            if resume and fout.exists() and (mdir / "counts.npy").exists():
                print(f"m={m}: done, skipping")
                continue
            acc = torch.zeros(len(words), len(self.layers), d, dtype=torch.float32, device=self.dev)
            cnt = torch.zeros(len(words), dtype=torch.float32, device=self.dev)
            rows = []
            work = []  # (meta, item)
            for t in tasks:
                for s in draw_support_sets(t, m, b["n_support_sets"], b["queries_per_class"], cfg["seed"]):
                    for lname, labels in lsets.items():
                        for swap in (0, 1):
                            work.append((dict(task_id=t["id"], tier=t["tier"], m=m, labelset=lname,
                                              set_idx=s.set_idx, swap=swap), self.build_items(s, labels, swap)))
            t0 = time.time()
            B = b["prefix_batch"]
            for i in tqdm(range(0, len(work), B), desc=f"m={m}", mininterval=30):
                chunk = work[i : i + B]
                res = self.run_batch([it for _, it in chunk], acc, cnt, widx)
                k = 0
                for meta, it in chunk:
                    for q in it["queries"]:
                        r = res[k]
                        k += 1
                        rows.append(dict(**meta, query=q["qword"], query_class=q["qcls"],
                                         logp_correct=r["logp_correct"], logp_incorrect=r["logp_incorrect"],
                                         pmass=r["pmass"], proto_margin=r["proto_margin"]))
                if self.dev == "mps" and i % (50 * B) == 0:
                    torch.mps.empty_cache()
            df = pd.DataFrame(rows)
            df["correct"] = (df.logp_correct > df.logp_incorrect).astype(float) + 0.5 * (df.logp_correct == df.logp_incorrect)
            df["proto_margin"] = df.proto_margin.map(lambda a: a.tolist())
            df.to_parquet(fout)
            mdir.mkdir(parents=True, exist_ok=True)
            means = (acc / cnt.clamp(min=1)[:, None, None]).cpu().numpy()
            for k, L in enumerate(self.layers):
                np.save(mdir / f"layer_{L}.npy", means[:, k].astype(np.float16))
            np.save(mdir / "counts.npy", cnt.cpu().numpy())
            json.dump(words, open(mdir / "words.json", "w"))
            json.dump(self.layers, open(rdir / "layers.json", "w"))
            print(f"m={m}: {len(df)} prompts in {time.time() - t0:.0f}s; acc={df.correct.mean():.3f}; "
                  f"words with 0 in-prompt occurrences: {(cnt == 0).sum().item()}")
            del acc, cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(cfg["seed"])
    tasks = load_tasks(cfg)
    runner = Runner(cfg)
    if args.selfcheck:
        maxdiff, lines = runner.selfcheck(tasks)
        p = out_dir(cfg) / "example_prompts.txt"
        p.write_text(f"# selfcheck max |logp cached - logp full| = {maxdiff:.4f}\n\n" + "\n".join(lines))
        print(open(p).read())
        tol = cfg.get("selfcheck_tol", 0.02)
        if not np.isfinite(maxdiff) or maxdiff > tol:
            raise SystemExit(f"SELFCHECK FAILED: max diff {maxdiff} > tol {tol}")
        return
    runner.run(tasks, resume=not args.no_resume)


if __name__ == "__main__":
    main()
