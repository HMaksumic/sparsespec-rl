#!/usr/bin/env python3
"""GPU check: grouped generation, repeated calls, changed weights, and restoration."""

import argparse
import faulthandler
import importlib.metadata
import json
import logging
import os
import sys
from pathlib import Path

from sparsespec_rl.inference import create_inference_backend
from sparsespec_rl.inference.weights import read_weights
from sparsespec_rl.results import run_metadata, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["sparsespec_fixed", "vllm"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, default=Path("results/scratch/inference.json"))
    args = parser.parse_args()
    faulthandler.enable(all_threads=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    print("Python:", sys.executable, sys.version, flush=True)
    print("Run:", vars(args), "job:", os.environ.get("SLURM_JOB_ID"), flush=True)
    for package in ("torch", "vllm", "transformers", "flashinfer-python"):
        try:
            print(package, importlib.metadata.version(package), flush=True)
        except importlib.metadata.PackageNotFoundError:
            print(package, "no distribution metadata", flush=True)
    print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH"), flush=True)
    print("Stage: import torch and tokenizer", flush=True)
    import torch
    from transformers import AutoTokenizer
    print("torch:", torch.__file__, "CUDA:", torch.version.cuda,
          "C++11 ABI:", torch._C._GLIBCXX_USE_CXX11_ABI, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = {key: tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False)
        for key, text in {"multiply": "What is 17 * 23? Reply with just the number.",
                          "add": "What is 2 + 3? Reply with just the number."}.items()}
    print("Stage: initialize", args.mode, flush=True)
    inference_backend = create_inference_backend(args.mode, args.model)
    reports = []

    def generate(stage, temperature=0.0):
        print("Stage:", stage, flush=True)
        batch = inference_backend.generate(prompts, num_samples=2, max_new_tokens=32,
                                            temperature=temperature, seed=7)
        assert list(batch.outputs) == list(prompts)
        assert all(len(group) == 2 for group in batch.outputs.values())
        assert all(0 < len(c.completion_token_ids) <= 32
                   for group in batch.outputs.values() for c in group)
        reports.append(batch.metrics)
        return {key: [c.completion_token_ids for c in group] for key, group in batch.outputs.items()}

    try:
        original = generate("initial greedy batch")
        assert generate("repeat greedy batch") == original, "repeated greedy generation changed"
        generate("stochastic batch", temperature=0.6)
        print("Stage: read full checkpoint and load changed weights", flush=True)
        weights = read_weights(args.model)
        norm = weights["model.norm.weight"].clone()
        weights["model.norm.weight"] = norm * 0
        changed_ack = inference_backend.load_weights(weights)
        changed = generate("generate with changed weights")
        assert all(all(t == 0 for t in tokens) for group in changed.values() for tokens in group), \
            "zero final norm did not reach the inference model"
        weights["model.norm.weight"] = norm
        print("Stage: restore original weights", flush=True)
        restored_ack = inference_backend.load_weights(weights)
        assert generate("generate with restored weights") == original, "restored weights differ from initial generation"
        decoded = {key: [tokenizer.decode(tokens) for tokens in group] for key, group in original.items()}
        write_json(args.out, {"passed": True, "outputs": decoded, "batches": reports,
                              "weight_loads": [changed_ack, restored_ack]},
                   run_metadata(seed=7, checkpoint_id=args.model, config=vars(args)))
        print(json.dumps({"passed": True, "outputs": decoded, "results": str(args.out)}, indent=2))
    finally:
        print("Stage: close inference backend", flush=True)
        inference_backend.close()


if __name__ == "__main__":
    main()
