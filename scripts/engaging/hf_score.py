#!/usr/bin/env python3
"""Score saved rollouts under the model with plain HuggingFace, to locate the dense path's sampling error.

    python scripts/engaging/hf_score.py --cell NAME=DIR [--cell NAME=DIR ...] --out results/hf_score/<id>.json

For every output token x_t of a request, with p_t the model's temperature-1 next-token distribution given the
prompt and x_<t:
    surprisal  s_t = -log p_t(x_t)        entropy  H_t = -sum_v p_t(v) log p_t(v)
A sampler that draws x_t ~ p_t has E[s_t - H_t] = 0 whatever p_t is. A noisier sampler gives a positive mean
excess, a sharper one a negative mean. Per cell this reports the mean excess (bootstrap CI over requests), the
same by output position (does the error grow with context?), and the share of tokens with p_t(x_t) < 1e-4
against the share expected under p_t (sum over positions of the probability mass below 1e-4).

The control is the HF reference's own samples (hf_reference.py), drawn from exactly this model; its excess shows
how far bf16 numerics alone move the statistic. The cell's DIR is a runner cell (DIR/attempt*/requests.json).
Requests are taken evenly by id, --per_cell of them, so every problem is covered.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

BINS = (0, 1024, 2048, 4096, 8192, 12288, 16384)
TAIL = 1e-4


def pick(reqs: list[dict], n: int) -> list[dict]:
    reqs = sorted(reqs, key=lambda r: int(r["id"]))
    if len(reqs) <= n:
        return reqs
    step = len(reqs) / n
    return [reqs[int(i * step)] for i in range(n)]


def prompt_text(r: dict) -> str:
    full, gen = r["tokens"], r["generated_tokens"]
    if not full.endswith(gen):
        raise SystemExit(f"request {r['id']}: tokens does not end with generated_tokens")
    return full[:len(full) - len(gen)]


def bootstrap_mean(per_req: list[tuple[float, int]], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Token-weighted mean of per-request sums, resampling requests."""
    tot = sum(s for s, _ in per_req) / max(1, sum(n for _, n in per_req))
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sample = [per_req[rng.randrange(len(per_req))] for _ in per_req]
        boots.append(sum(s for s, _ in sample) / max(1, sum(n for _, n in sample)))
    boots.sort()
    return tot, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", action="append", required=True, help="NAME=DIR")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=os.environ.get("SSRL_MODEL", "Qwen/Qwen3-1.7B"))
    ap.add_argument("--per_cell", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=2048, help="positions per lm_head/log-softmax chunk")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    lm_head = model.get_output_embeddings()
    out = {"model": a.model, "per_cell": a.per_cell, "bins": BINS, "tail": TAIL, "cells": {}}
    t0 = time.time()
    for spec in a.cell:
        name, d = spec.split("=", 1)
        files = sorted(Path(d).glob("attempt*/requests.json"))
        if not files:
            raise SystemExit(f"{name}: no requests.json under {d}")
        reqs = pick(json.loads(files[-1].read_text()), a.per_cell)
        per_req, by_bin = [], {i: [0.0, 0.0, 0] for i in range(len(BINS) - 1)}  # excess sum, surprisal sum, count
        tail_obs = tail_exp = 0.0
        n_tok = 0
        for r in reqs:
            p_ids = tok(prompt_text(r), add_special_tokens=False)["input_ids"]
            if len(p_ids) != int(r["len_input"]):
                raise SystemExit(f"{name} request {r['id']}: prompt re-tokenizes to {len(p_ids)}, not {r['len_input']}")
            o_ids = [int(t) for t in (r["output_token_ids"] if isinstance(r["output_token_ids"], list)
                                      else json.loads(r["output_token_ids"]))]
            if not o_ids:
                continue
            ids = torch.tensor([p_ids + o_ids], device="cuda")
            with torch.inference_mode():
                h = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
                # position i predicts token i+1: output token j sits at len(p)+j, predicted from len(p)+j-1
                start = len(p_ids) - 1
                exc_sum = 0.0
                for c0 in range(0, len(o_ids), a.chunk):
                    c1 = min(len(o_ids), c0 + a.chunk)
                    logits = lm_head(h[start + c0:start + c1]).float()
                    logp = torch.log_softmax(logits, dim=-1)
                    tgt = torch.tensor(o_ids[c0:c1], device="cuda")
                    s = -logp.gather(1, tgt[:, None])[:, 0]
                    p = logp.exp()
                    ent = -(p * logp).sum(-1)
                    exc = (s - ent).tolist()
                    sur = s.tolist()
                    tail_obs += float((s > -math.log(TAIL)).sum())
                    tail_exp += float((p * (p < TAIL)).sum())
                    for j, (e, su) in enumerate(zip(exc, sur)):
                        pos = c0 + j
                        b = next(i for i in range(len(BINS) - 1) if pos < BINS[i + 1]) if pos < BINS[-1] else len(BINS) - 2
                        by_bin[b][0] += e
                        by_bin[b][1] += su
                        by_bin[b][2] += 1
                    exc_sum += sum(exc)
            per_req.append((exc_sum, len(o_ids)))
            n_tok += len(o_ids)
        mean, lo, hi = bootstrap_mean(per_req)
        out["cells"][name] = {
            "dir": d, "requests": len(per_req), "tokens": n_tok,
            "excess_nats": mean, "excess_ci": [lo, hi],
            "tail_share_observed": tail_obs / n_tok, "tail_share_expected": tail_exp / n_tok,
            "by_position": [{"from": BINS[i], "to": BINS[i + 1], "tokens": v[2],
                             "excess_nats": v[0] / v[2] if v[2] else None,
                             "surprisal_nats": v[1] / v[2] if v[2] else None} for i, v in by_bin.items()],
        }
        c = out["cells"][name]
        print(f"{name:12s} {len(per_req):3d} req {n_tok:8d} tok  excess {mean:+.4f} nats [{lo:+.4f}, {hi:+.4f}]  "
              f"tail obs {c['tail_share_observed']:.5f} exp {c['tail_share_expected']:.5f}  ({time.time() - t0:.0f}s)",
              flush=True)
        print("   by position: " + "  ".join(f"{b['from'] // 1024}-{b['to'] // 1024}K {b['excess_nats']:+.3f}"
                                         for b in c["by_position"] if b["tokens"]), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
