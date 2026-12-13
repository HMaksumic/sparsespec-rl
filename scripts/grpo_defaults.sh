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

# Shared by login-node preflight and the GPU job (SSRL_GPU_TYPE is exported).
# Keep the complete 8 x 8 GRPO batch; serialize only rollout generation.
# This is a memory estimate for L40S, not a full-length GPU verification.
case "${SSRL_GPU_TYPE:-}" in
  l40s|L40S)
    GRPO_DEFAULT_ARGS+=(
      --max-new-tokens 4096
      --max-model-len 8192
      --inference-memory-gb 5
      --rollout-batch-size 1
      --verify-training-memory
    )
    ;;
esac
