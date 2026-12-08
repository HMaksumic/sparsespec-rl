#!/usr/bin/env bash
# S3R-style Qwen3-1.7B comparison. User arguments follow these defaults and win.
# Training remains plain GRPO; no DAPO clipping/soft overlong penalty is added.
GRPO_DEFAULT_ARGS=(
  --backend vllm
  --steps 50
  --prompts-per-step 8
  --group-size 8
  --max-new-tokens 16384
  --max-model-len 32768
  --temperature 1.0
  --learning-rate 1e-5
  --epochs 1
  --beta 0
  --draft-length 6
  --budget 0.05
  --min-budget 192
  --controller-window 8
  --gradient-checkpointing
  --inference-memory-gb 32
  --gpu-memory-utilization 0.25
  --checkpoint-every 10
)
