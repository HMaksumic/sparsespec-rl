"""Train a Qwen policy with synchronous GRPO rollouts."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

import torch

from .rewards import DAPO_SUFFIX, score_completion
from .rollouts import Generation, HFDenseBackend, Prompt, chat_tokens, response_logprobs
from .checkpoints import (compact_record, load_checkpoint, restore_random_states,
                          save_checkpoint, training_config)
from .provenance import model_identity, training_provenance
from .metrics import inference_summary
from ..results import json_compatible


def group_advantages(rewards):
    centered = rewards - rewards.mean(dim=-1, keepdim=True)
    return centered / rewards.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)


def grpo_loss(current, old, advantage, clip, reference=None, beta=0.0):
    ratio = (current - old).exp()
    objective = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    if reference is None:
        return -objective.mean(), None
    difference = reference - current
    kl = (difference.expm1() - difference).mean()
    return -objective.mean() + beta * kl, kl


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def verify_training_memory(model, prompt, generation, args):
    """Probe the maximum response with resident inference and simulated Adam state.

    No optimizer step or policy update occurs. Probe gradients and temporary
    moment buffers are discarded, and the random state is restored.
    """
    moments = []
    training = model.training
    devices = [model.device.index or 0] if model.device.type == 'cuda' else []
    print(f'GRPO stage: training memory probe prompt={len(prompt)} '
          f'response={generation.max_new_tokens} with two FP32 Adam moments', flush=True)
    try:
        for parameter in model.parameters():
            moments.extend(torch.empty_like(parameter, dtype=torch.float32) for _ in range(2))
            # Later responses accumulate into an already allocated gradient set.
            parameter.grad = torch.zeros_like(parameter)
        model.train(args.gradient_checkpointing)
        with torch.random.fork_rng(devices=devices):
            response = (prompt[-1],) * generation.max_new_tokens
            scores = response_logprobs(model, prompt, response, generation.temperature,
                                       model.device.type == 'cuda' and args.backend != 'hf')
            (-scores.mean()).backward()
            synchronize(model.device)
        print('GRPO stage: training memory probe passed (no policy update)', flush=True)
    finally:
        model.zero_grad(set_to_none=True)
        moments.clear()
        model.train(training)


def optimize(model, optimizer, trajectories, rewards, generation, args, reference=None):
    """Averages masked response losses without retaining a whole rollout batch's logits."""
    temperature = generation.temperature
    advantages = group_advantages(rewards).reshape(-1)
    amp = model.device.type == "cuda" and args.backend != "hf"
    synchronize(model.device)
    start = perf_counter()
    with torch.no_grad():
        old = [response_logprobs(model, p.token_ids, c.token_ids, temperature, amp)
               for p, c in trajectories]
        ref = ([response_logprobs(reference, p.token_ids, c.token_ids, temperature, amp)
                for p, c in trajectories] if reference is not None else [None] * len(old))
    synchronize(model.device)
    score_time = perf_counter() - start
    start = perf_counter()
    losses, kls, norms = [], [], []
    updated = False
    for _ in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        epoch_losses, epoch_kls = [], []
        for (prompt, result), adv, prior, baseline in zip(trajectories, advantages, old, ref, strict=True):
            current = response_logprobs(model, prompt.token_ids, result.token_ids, temperature, amp)
            loss, kl = grpo_loss(current, prior, adv, args.clip_epsilon, baseline, args.beta)
            (loss / len(trajectories)).backward()
            epoch_losses.append(loss.detach())
            if kl is not None:
                epoch_kls.append(kl.detach())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm, error_if_nonfinite=True)
        batch_loss = torch.stack(epoch_losses).mean().item()
        batch_kl = torch.stack(epoch_kls).mean().item() if epoch_kls else None
        if not torch.isfinite(torch.stack(epoch_losses)).all().item():
            raise RuntimeError("nonfinite GRPO loss")
        magnitude = norm.item()
        if magnitude > 0:
            optimizer.step()
            updated = True
        losses.append(batch_loss)
        if batch_kl is not None:
            kls.append(batch_kl)
        norms.append(magnitude)
    optimizer.zero_grad(set_to_none=True)
    synchronize(model.device)
    return {
        "loss": mean(losses), "kl": mean(kls) if kls else None, "grad_norm": max(norms),
        "updated": updated, "scoring_seconds": score_time, "optimization_seconds": perf_counter() - start,
    }


def train_step(model, backend, optimizer, tokenizer, examples, generation, args, version, reference=None):
    group = args.group_size
    batch = [
        Prompt(row["prompt_id"], f"{row['prompt_id']}:{i}", tokens)
        for row in examples
        for tokens in [chat_tokens(tokenizer, row["messages"], thinking=not args.no_thinking)]
        for i in range(group)
    ]
    with backend.lock:
        step_start = perf_counter()
        print(f"GRPO stage: generate policy={backend.policy_version}", flush=True)
        rollouts = backend.generate(batch, generation)
        trajectories = list(zip(batch, rollouts.completions, strict=True))
        snapshot = backend.policy_version
        if any(p.rollout_id != c.rollout_id or c.policy_version != snapshot for p, c in trajectories):
            raise RuntimeError("rollout ordering or policy snapshot mismatch")
        reward_start = perf_counter()
        rewards = [
            score_completion(tokenizer, result, examples[i // group]["answer"])
            for i, result in enumerate(rollouts.completions)
        ]
        reward_seconds = perf_counter() - reward_start
        reward_tensor = torch.tensor(rewards, device=model.device, dtype=torch.float32).reshape(-1, group)
        model.train(args.gradient_checkpointing)
        try:
            print("GRPO stage: score and optimize", flush=True)
            logs = optimize(model, optimizer, trajectories, reward_tensor, generation, args, reference)
        finally:
            model.eval()
        sync_start = perf_counter()
        if logs["updated"]:
            print(f"GRPO stage: load_weights policy={version}", flush=True)
            state = None if args.backend == "hf" else model.state_dict()
            backend.update_policy(state, version)
        sync_seconds = perf_counter() - sync_start if logs["updated"] else 0.0
    return logs | {
        "rollout_seconds": rollouts.total_seconds, "reward_seconds": reward_seconds, "sync_seconds": sync_seconds,
        "step_seconds": perf_counter() - step_start, "reward_mean": mean(rewards),
        "reward_nonconstant_groups": (reward_tensor.var(dim=-1, unbiased=False) > 0).sum().item(),
        "committed_tokens": rollouts.token_count,
        "completions": len(rollouts.completions),
        "truncated": sum(result.finish_reason == "length" for result in rollouts.completions),
        "rollout_method": rollouts.method, "rollout_policy": snapshot, "next_policy": backend.policy_version,
        "prompt_ids": [row["prompt_id"] for row in examples],
        "budget_decisions": rollouts.decisions,
        "inference_metrics": rollouts.metrics,
        "peak_training_process_gpu_bytes": (torch.cuda.max_memory_allocated(model.device)
                                             if model.device.type == 'cuda' else None),
    }


def load_examples(path):
    examples = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            prompt_id = row.get("prompt_id", row.get("id"))
            messages = row.get("messages", row.get("prompt"))
            answer = row.get("answer", row.get("ground_truth"))
            if (prompt_id is None or not isinstance(messages, list) or not messages
                    or any(not isinstance(m, dict) or not isinstance(m.get("role"), str)
                           or not isinstance(m.get("content"), str) for m in messages)
                    or messages[-1]["role"] != "user" or not isinstance(answer, (str, int, float))
                    or isinstance(answer, bool) or not str(answer).strip()):
                raise ValueError(f"{path}:{line_number}: expected a prompt ID, chat messages and an answer")
            prompt_id = str(prompt_id)
            if prompt_id in seen:
                raise ValueError(f"{path}:{line_number}: duplicate prompt ID {prompt_id}")
            seen.add(prompt_id)
            content = messages[-1]["content"]
            if not content.endswith(DAPO_SUFFIX):
                messages = [*messages[:-1], {**messages[-1], "content": content + DAPO_SUFFIX}]
            examples.append({"prompt_id": prompt_id, "messages": messages, "answer": str(answer)})
    return examples


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-only', action='store_true', help='CPU input checks only; do not load weights or use CUDA')
    parser.add_argument("--backend", choices=("hf", "dense", "fixed", "adaptive", "vllm"), default="hf")
    parser.add_argument("--model", default=os.environ.get("SSRL_MODEL", "Qwen/Qwen3-1.7B"))
    parser.add_argument("--data", type=Path, required=True, help="JSONL from scripts/prep_dapo.py")
    parser.add_argument("--out", type=Path, required=True, help="new step-log path")
    parser.add_argument("--run-name", help="label used in comparison reports")
    parser.add_argument("--export", type=Path, help="new directory for the trained checkpoint")
    parser.add_argument("--resume", type=Path, help="completed step-NNNNNN checkpoint directory")
    parser.add_argument('--trust-resume', action='store_true',
                        help='reuse saved input fingerprints instead of rehashing model/data/calibration files')
    parser.add_argument("--checkpoint-dir", type=Path, help="defaults to OUT-stem-checkpoints")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument('--checkpoint-keep', type=int, default=1,
                        help='completed checkpoints to retain per checkpoint directory; 0 keeps all')
    parser.add_argument("--controller-model", type=Path, help="async window calibration JSON for adaptive")
    parser.add_argument("--profile-dir", type=Path, help="new directory for sparse iteration logs")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--prompts-per-step", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument('--rollout-batch-size', type=int, help='maximum simultaneous requests; complete GRPO groups are still collected')
    parser.add_argument('--prefill-chunk-size', type=int, help='native prefill chunk size; bounds temporary sampling buffers')
    parser.add_argument('--score-share', type=int, default=1,
                        help='fixed SparseSpec draft selection sharing group size; 1 disables sharing')
    parser.add_argument('--score-share-own-first', type=int, default=2,
                        help='initial layers that keep their own draft selection')
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument('--verify-training-memory', action='store_true',
                        help='probe maximum-length scoring/backward with simulated Adam state before rollouts')
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--budget", type=float, default=0.05)
    parser.add_argument("--draft-length", type=int, default=6)
    parser.add_argument("--min-budget", type=int, default=192)
    parser.add_argument("--controller-window", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--inference-memory-gb", type=float, default=8)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.25)
    args = parser.parse_args(argv)

    if args.trust_resume and not args.resume:
        parser.error('--trust-resume requires --resume')
    if args.score_share < 1 or args.score_share_own_first < 0:
        parser.error('invalid score-sharing group/leading-layer count')
    if args.score_share > 1 and args.backend != 'fixed':
        parser.error('--score-share requires --backend fixed')

    positive = (args.temperature, args.learning_rate, args.max_grad_norm, args.inference_memory_gb)
    if (min(args.steps, args.prompts_per_step, args.epochs, args.min_budget, args.checkpoint_every) < 1
            or args.group_size < 2 or (args.rollout_batch_size is not None and args.rollout_batch_size < 1)
            or (args.prefill_chunk_size is not None and args.prefill_chunk_size < 1)
            or not all(isfinite(x) and x > 0 for x in positive)
            or not 0 < args.clip_epsilon < 1 or not isfinite(args.beta) or args.beta < 0
            or not 0 < args.budget <= 1 or args.controller_window < 1 or args.max_model_len < 1
            or not 0 < args.gpu_memory_utilization < 1 or not 0 <= args.seed < 2**32):
        parser.error("invalid training settings")
    if args.checkpoint_keep < 0:
        parser.error('--checkpoint-keep must be nonnegative')
    journal_path = args.out.with_suffix('.steps.jsonl')
    if any(path is not None and path.exists() for path in (args.out, args.export, args.profile_dir, journal_path)):
        parser.error("log, profile and export paths must be new")
    if args.out.with_suffix('.run.json').exists():
        parser.error('run metadata path must be new')
    if (args.backend == "adaptive") != (args.controller_model is not None):
        parser.error("--controller-model is required for adaptive rollouts and only used there")
    if args.profile_dir and args.backend not in ("fixed", "adaptive"):
        parser.error("--profile-dir requires sparse rollouts")
    device = 'cpu' if args.preflight_only else args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not args.preflight_only and ((device == "cuda" and not torch.cuda.is_available()) or (device == "cpu" and args.backend != "hf")):
        parser.error("CUDA is required by the selected device or rollout backend")
    if args.backend != "hf" and not Path(args.model).is_dir():
        parser.error("native rollouts require a local SparseSpec-compatible checkpoint directory")
    try:
        Generation(args.max_new_tokens, args.temperature, args.draft_length, args.seed)
        rows = load_examples(args.data)
        if args.controller_model:
            from ..inference.window_integration import window_controller_factory

            window_controller_factory(args.controller_model, budget=args.budget, k=args.draft_length,
                                      minimum=args.min_budget, window=args.controller_window)
        config = training_config(args)
        if args.trust_resume:
            print(f'GRPO stage: load trusted checkpoint {args.resume} '
                  '(read optimizer state; reuse saved input fingerprints)', flush=True)
            checkpoint = load_checkpoint(args.resume, config=config, data_sha256=None, trust_files=True)
            config['base_model_sha256'] = checkpoint['config']['base_model_sha256']
            config['controller_sha256'] = checkpoint['config'].get('controller_sha256')
            base_model = dict(path=str(Path(args.model).resolve()), sha256=config['base_model_sha256'])
            data_sha256 = checkpoint['data_sha256']
        else:
            print('GRPO stage: fingerprint base checkpoint and data', flush=True)
            base_model = model_identity(args.model)
            config['base_model_sha256'] = base_model['sha256']
            config['controller_sha256'] = (sha256(args.controller_model.read_bytes()).hexdigest()
                                           if args.controller_model else None)
            data_sha256 = sha256(args.data.read_bytes()).hexdigest()
            if args.resume:
                print(f'GRPO stage: load checkpoint optimizer state {args.resume}', flush=True)
            checkpoint = load_checkpoint(args.resume, config=config, data_sha256=data_sha256) if args.resume else None
        if checkpoint and checkpoint.get('resume_execution_changes'):
            print('GRPO resume execution changes: ' + json.dumps(checkpoint['resume_execution_changes']), flush=True)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    if checkpoint and args.steps <= checkpoint['step']:
        parser.error('--steps is the total target and must exceed the resumed step')
    checkpoint_dir = args.checkpoint_dir or args.out.with_name(args.out.stem + '-checkpoints')
    first_step = checkpoint['step'] + 1 if checkpoint else 1
    for step in range(first_step, args.steps + 1):
        if (step % args.checkpoint_every == 0 or step == args.steps) and (checkpoint_dir / f'step-{step:06d}').exists():
            parser.error(f'checkpoint destination already exists: {checkpoint_dir / f"step-{step:06d}"}')
    if len(rows) < args.prompts_per_step:
        parser.error("dataset is smaller than the prompt batch")

    if args.preflight_only:
        from transformers import AutoConfig, AutoTokenizer

        try:
            metadata = AutoConfig.from_pretrained(args.model, local_files_only=True)
            tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
            if args.gradient_checkpointing and metadata.attention_dropout != 0:
                raise ValueError('gradient checkpointing requires a zero-dropout policy')
            if args.max_model_len > metadata.max_position_embeddings:
                raise ValueError('max model length exceeds checkpoint context capacity')
            lengths = [len(chat_tokens(tokenizer, row['messages'], thinking=not args.no_thinking)) for row in rows]
            if not min(lengths):
                raise ValueError('tokenizer returned an empty prompt')
            headroom = args.draft_length + 1 if args.backend in ('fixed', 'adaptive') else 0
            if max(lengths) + args.max_new_tokens + headroom > args.max_model_len:
                raise ValueError('prompt + response + speculative headroom exceeds max model length')
        except (OSError, TypeError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(dict(passed=True, scope='cpu_training_inputs', backend=args.backend,
                              examples=len(rows), max_prompt_tokens=max(lengths),
                              max_new_tokens=args.max_new_tokens, base_model_sha256=base_model['sha256'],
                              data_sha256=data_sha256, resumed_step=checkpoint['step'] if checkpoint else None)), flush=True)
        return

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    print(f"GRPO stage: load tokenizer and training policy model={args.model} device={device}", flush=True)
    policy_source = args.resume / 'model' if args.resume else args.model
    tokenizer = AutoTokenizer.from_pretrained(policy_source)
    model = AutoModelForCausalLM.from_pretrained(policy_source, torch_dtype=torch.float32).to(device).eval()
    if args.gradient_checkpointing:
        if model.config.attention_dropout != 0:
            parser.error("gradient checkpointing requires a zero-dropout policy")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    reference = None
    if args.beta:
        reference = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
        reference.to(device).eval().requires_grad_(False)
    if args.profile_dir:
        args.profile_dir.mkdir(parents=True, exist_ok=False)
    if args.backend == "hf":
        backend = HFDenseBackend(model, tokenizer, args.model)
    else:
        from .inference import create_rollout_backend

        print(f"GRPO stage: construct resident inference backend={args.backend}", flush=True)
        backend = create_rollout_backend(args, args.model)
    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0)
        if args.verify_training_memory:
            prompts = [chat_tokens(tokenizer, row['messages'], thinking=not args.no_thinking) for row in rows]
            verify_training_memory(model, max(prompts, key=len),
                                   Generation(args.max_new_tokens, args.temperature, args.draft_length, args.seed), args)
            del prompts
        rng = random.Random(args.seed)
        run = training_provenance(args, base_model=base_model, data_sha256=data_sha256,
                                  checkpoint=checkpoint, model=model)
        first_step, elapsed_before, history = 1, 0.0, []
        if checkpoint:
            print(f"GRPO stage: restore checkpoint step={checkpoint['step']} "
                  f"next_step={checkpoint['step'] + 1} target_steps={args.steps}", flush=True)
            optimizer.load_state_dict(checkpoint['optimizer'])
            backend.update_policy(None if args.backend == 'hf' else model.state_dict(), checkpoint['policy_version'])
            restore_random_states(checkpoint['random_states'], rng)
            first_step = checkpoint['step'] + 1
            elapsed_before = checkpoint['wall_seconds']
            history = checkpoint['history']
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.with_suffix('.run.json').open('x', encoding='utf-8') as metadata:
            metadata.write(json.dumps(dict(run=run, prior_history=history), allow_nan=False, indent=2) + '\n')
        start = perf_counter()
        with args.out.open("x", encoding="utf-8") as stream, journal_path.open('x', encoding='utf-8') as journal:
            for step in range(first_step, args.steps + 1):
                examples = rng.sample(rows, args.prompts_per_step)
                generation = Generation(args.max_new_tokens, args.temperature, args.draft_length, rng.randrange(2**32))
                row = train_step(model, backend, optimizer, tokenizer, examples, generation, args,
                                 f"{args.model}@grpo-{step}", reference)
                row.update(step=step, wall_seconds=elapsed_before + perf_counter() - start,
                           generation=asdict(generation), run=run, run_id=run['run_id'],
                           segment_id=run['segment_id'], checkpoint_seconds=0.0,
                           inference_summary=inference_summary(row['inference_metrics']))
                # Normalize before retaining checkpoint history as well as JSONL.
                row = json_compatible(row)
                history.append(compact_record(row))
                # Persist small completed-step metrics before a multi-GB save
                # can consume the remaining quota. The main log retains native
                # arrays and successful checkpoint timings as before.
                journal.write(json.dumps(dict(compact_record(row), run=run), allow_nan=False) + '\n')
                journal.flush()
                os.fsync(journal.fileno())
                if step % args.checkpoint_every == 0 or step == args.steps:
                    print(f'GRPO stage: save checkpoint step={step}', flush=True)
                    saved, manifest = save_checkpoint(
                        checkpoint_dir, model=model, tokenizer=tokenizer, optimizer=optimizer, rng=rng,
                        step=step, policy_version=backend.policy_version, config=config,
                        data_sha256=data_sha256, run=run, history=history, wall_seconds=row['wall_seconds'],
                        keep=args.checkpoint_keep)
                    row.update(checkpoint=str(saved), checkpoint_seconds=manifest['checkpoint_seconds'],
                               wall_seconds=elapsed_before + perf_counter() - start)
                    history[-1] = compact_record(row)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                print(f"step {step} reward {row['reward_mean']:.3f} grad norm {row['grad_norm']:.3g} "
                      f"rollout {row['rollout_seconds']:.2f}s updated {row['updated']}", flush=True)
        if args.export:
            args.export.mkdir(parents=True, exist_ok=False)
            model.save_pretrained(args.export, safe_serialization=True)
            tokenizer.save_pretrained(args.export)
            (args.export / "training_run.json").write_text(
                json.dumps(run | {"final_policy": backend.policy_version}, indent=2) + "\n", encoding="utf-8",
            )
    finally:
        close = getattr(backend, "close", None)
        if close is not None:
            close()


if __name__ == "__main__":
    main()
