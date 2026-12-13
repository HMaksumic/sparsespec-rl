#!/usr/bin/env python3
"""Independent sampling reference for the dense-vs-speculative accuracy gap (plan dense_check).

    python scripts/engaging/hf_reference.py --out results/hf_reference/<id> [--n 256 --group 4 --seed 0]

SparseSpec's dense path answers opt_final's 64 DAPO problems 13.5 points worse than its speculative path. With
exact speculative sampling both should draw from the model's distribution, so one of them does not. This draws
the same prompts (ssrl_run.dapo_prompts, same seed, chat template, tokenizer) from Qwen3-1.7B with plain
HuggingFace sampling: temperature 1, no top-k, no top-p, no repetition penalty, 16K tokens in total like the
cells. Whichever SparseSpec path matches its accuracy samples the model's distribution.

Output looks like a runner cell, so scripts/analyze_quality.py scores it next to the SparseSpec runs:
  <out>/cells/hf_ref/result.json            {"status": "ok", "cell": {...}}
  <out>/cells/hf_ref/attempt1/requests.json [{"id", "len_input", "len_output", "output_token_ids", "tokens",
                                              "generated_tokens"}]
Batches are saved as they finish (<out>/cells/hf_ref/attempt1/batch_<i>.json), so a requeued job resumes.

A second, independent run of the same problems needs its own --out and --sample_seed.

Several jobs may share one --out, one per GPU type, so the reference runs on whichever GPU frees up first. The
first to start claims it (<out>/cells/hf_ref/claim). The others exit 0 while that job runs, take over (resuming
its batches) if it died, and exit at once once result.json exists. The GPU type changes speed, not the output's
distribution: every job uses the same prompts, sampler settings, batch size and seeds.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def generation_kwargs(tokenizer, model, max_new_tokens: int) -> dict:
    """Pure temperature-1 sampling: Qwen3's generation_config sets temperature 0.6, top_k 20, top_p 0.95, which
    must all be overridden or the reference samples a different distribution than the cells.

    transformers >= 4.50 replaces every field of a passed generation_config that equals the global default
    (temperature 1.0, top_p 1.0) with the model's value, unless use_model_defaults=False. Without it this ran at
    temperature 0.6 and top_p 0.95."""
    from transformers import GenerationConfig

    eos = model.generation_config.eos_token_id
    cfg = GenerationConfig(do_sample=True, temperature=1.0, top_k=0, top_p=1.0, min_p=None, repetition_penalty=1.0,
                           max_new_tokens=max_new_tokens, eos_token_id=eos,
                           pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos[0])
    return {"generation_config": cfg, "use_model_defaults": False}


def check_effective(model, kw: dict) -> dict:
    """The config generate() will actually sample with, which must be pure temperature-1 sampling."""
    eff, _ = model._prepare_generation_config(kw["generation_config"], use_model_defaults=kw["use_model_defaults"])
    got = {k: getattr(eff, k, None) for k in ("do_sample", "temperature", "top_k", "top_p", "min_p",
                                              "repetition_penalty", "typical_p", "epsilon_cutoff", "eta_cutoff")}
    ok = (got["do_sample"] is True and got["temperature"] == 1.0 and got["top_k"] in (0, None)
          and got["top_p"] in (1.0, None) and got["min_p"] is None and got["repetition_penalty"] in (1.0, None)
          and got["typical_p"] in (1.0, None) and not got["epsilon_cutoff"] and not got["eta_cutoff"])
    if not ok:
        raise SystemExit(f"hf_reference: generate() would not sample at pure temperature 1: {got}")
    return got


def saved_ids(att: Path) -> set[int]:
    return {r["id"] for bf in att.glob("batch_*.json") for r in json.loads(bf.read_text())}


def plan_batches(n: int, saved: set[int], batch: int) -> list[list[int]]:
    todo = [i for i in range(n) if i not in saved]
    return [todo[k:k + batch] for k in range(0, len(todo), batch)]


def assemble(att: Path, n: int) -> list[dict] | None:
    """All n requests in id order, or None if any is missing. A request saved twice keeps its first copy."""
    by_id: dict[int, dict] = {}
    for bf in sorted(att.glob("batch_*.json")):
        for r in json.loads(bf.read_text()):
            by_id.setdefault(r["id"], r)
    if sorted(by_id) != list(range(n)):
        return None
    return [by_id[i] for i in range(n)]


def job_running(job: str) -> bool:
    try:
        out = subprocess.run(["squeue", "-h", "-j", job, "-t", "R,CG", "-o", "%i"], capture_output=True, text=True,
                             timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return job in out.split()


def claim(cell: Path, me: str) -> bool:
    """True if this job should generate: nobody has claimed the reference, we already own it, or its owner died."""
    if (cell / "result.json").exists():
        print(f"hf_reference: {cell}/result.json already exists; nothing to do", flush=True)
        return False
    f = cell / "claim"
    try:
        fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, me.encode())
        os.close(fd)
        return True
    except FileExistsError:
        owner = f.read_text().strip()
    if owner == me:
        return True
    if job_running(owner):
        print(f"hf_reference: job {owner} is already generating this reference; exiting", flush=True)
        return False
    print(f"hf_reference: claim holder {owner} is not running; taking over from its saved batches", flush=True)
    f.write_text(me)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=os.environ.get("SSRL_MODEL", "Qwen/Qwen3-1.7B"))
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0, help="DAPO prompt sample (opt_final: 0)")
    ap.add_argument("--clip", type=int, default=16384, help="prompt + output tokens, as the cells' --clip_length")
    ap.add_argument("--batch", type=int, default=0, help="0: 32 on GPUs with >= 100 GiB, else 16")
    ap.add_argument("--sample_seed", type=int, default=1000,
                    help="batch starting at request i uses torch seed sample_seed + i; a second run needs another")
    ap.add_argument("--deadline", type=float, default=0.0,
                    help="unix time the job ends; stop (exit 3) rather than start a batch that would not finish")
    a = ap.parse_args()

    # HF's dynamic KV cache grows by concatenation; without this an 80 GB H100 lost 29 GiB to fragmentation and ran
    # out of memory at batch 32.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ssrl_run import dapo_prompts

    path = os.environ.get("SSRL_DAPO_FILE") or os.path.join(os.environ["SSRL_SCRATCH"], "data",
                                                             "dapo_math17k_unique.jsonl")
    prompts, ids = dapo_prompts(a.model, a.n, a.group, a.seed, path)
    cell = a.out / "cells" / "hf_ref"
    att = cell / "attempt1"
    att.mkdir(parents=True, exist_ok=True)
    if not claim(cell, os.environ.get("SLURM_JOB_ID", f"pid{os.getpid()}")):
        return 0

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.cuda().eval()
    if a.batch <= 0:
        a.batch = 32 if torch.cuda.get_device_properties(0).total_memory >= 100 * 2**30 else 16
    print(f"hf_reference: {len(prompts)} prompts ({len(set(ids))} problems), seed {a.seed}, batch {a.batch}, "
          f"torch {torch.__version__}", flush=True)

    print("effective sampling settings:", check_effective(model, generation_kwargs(tok, model, a.clip)), flush=True)

    # Saved batches are named by their first request id and length, so a job that resumes on another GPU type
    # (another batch size) generates exactly the requests still missing. Batch size and seed change which random
    # numbers each request gets, not the distribution it is sampled from.
    t0 = time.time()
    chunks = plan_batches(len(prompts), saved_ids(att), a.batch)
    todo = sum(len(c) for c in chunks)
    print(f"{len(prompts) - todo} requests already saved, {todo} to generate", flush=True)
    batch_s = 1800.0  # until one is measured: 21 min per batch of 16 on an H100
    for chunk in chunks:
        if a.deadline and time.time() + 1.15 * batch_s > a.deadline:
            print(f"stopping: a batch takes ~{batch_s:.0f}s and the job ends in {a.deadline - time.time():.0f}s; "
                  f"{len(saved_ids(att))}/{len(prompts)} saved", flush=True)
            return 3
        tb = time.time()
        b0 = chunk[0]
        bf = att / f"batch_{b0:03d}_{len(chunk):02d}.json"
        texts = [prompts[i] for i in chunk]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        width = enc["input_ids"].shape[1]
        lens = enc["attention_mask"].sum(1).tolist()
        kw = generation_kwargs(tok, model, a.clip - max(lens))
        torch.manual_seed(a.sample_seed + b0)
        with torch.inference_mode():
            out = model.generate(**enc, **kw)
        rows = []
        eos = set(kw["generation_config"].eos_token_id)
        for i, text in enumerate(texts):
            gen = out[i, width:].tolist()
            end = next((j + 1 for j, t in enumerate(gen) if t in eos), len(gen))  # keep the stop token, drop pads
            gen = gen[:end]
            gtext = tok.decode(gen, skip_special_tokens=True)
            rows.append({"id": chunk[i], "len_input": int(lens[i]), "len_output": len(gen), "output_token_ids": gen,
                         "tokens": text + gtext, "generated_tokens": gtext})
        tmp = bf.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows))
        tmp.replace(bf)
        batch_s = time.time() - tb
        print(f"  {len(saved_ids(att))}/{len(prompts)} requests, {time.time() - t0:.0f}s", flush=True)

    rows = assemble(att, len(prompts))
    if rows is None:
        print(f"incomplete: {len(saved_ids(att))}/{len(prompts)}", flush=True)
        return 1
    (att / "requests.json").write_text(json.dumps(rows))
    res = {"status": "ok", "cell": {"tag": "hf_ref", "prompt_seed": a.seed, "clip_length": a.clip, "group": a.group,
                                    "num_requests": a.n, "model": a.model, "sampler": "transformers generate, T=1",
                                    "sample_seed": a.sample_seed},
           "duration_s": time.time() - t0}
    (cell / "result.json").write_text(json.dumps(res, indent=2))
    print(f"done: {cell}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
