#!/usr/bin/env python3
"""Bounded GPU memory stress test; synthetic outputs, never a training result."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

ARMS = ('dense', 'fixed', 'adaptive')


def write_report(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def verdict(phases, *, observed, requested, responses, response_tokens, token_limit, minimum_free):
    """A successful short/serialized rollout must not masquerade as a full test."""
    issues = []
    if observed < requested:
        issues.append(f'KV admission reached only {observed}/{requested} simultaneous requests')
    if responses != requested or response_tokens != requested * token_limit:
        issues.append('not every requested response reached its full token limit')
    if not phases:
        issues.append('no memory measurements')
    elif min(p['estimated_peak_free_bytes'] for p in phases) < minimum_free * 2**30:
        issues.append(f'less than {minimum_free:g} GiB estimated headroom at peak reservation')
    return issues


def memory_snapshot(torch, name):
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    # Include non-PyTorch usage, estimating it at this phase's end. This is a
    # conservative diagnostic estimate, not continuous driver-memory telemetry.
    external = max(0, total - free - torch.cuda.memory_reserved())
    result = dict(phase=name, total_bytes=total, end_free_bytes=free,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  estimated_peak_free_bytes=total - external - torch.cuda.max_memory_reserved())
    print('PROBE_MEMORY ' + json.dumps(result), flush=True)
    return result


def worker(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from sparsespec_rl.grpo.inference import create_rollout_backend
    from sparsespec_rl.grpo.rollouts import response_logprobs, chat_tokens
    from sparsespec_rl.grpo.train import load_examples

    arm = args.worker
    report_path = args.out / arm / 'summary.json'
    phases = []
    stage = 'checkpoint_restore'
    backend = None
    report = dict(passed=False, scope='synthetic_gpu_memory_stress_only', backend=arm,
                  sampling_exactness_verified=False, production_checkpoint_written=False,
                  max_new_tokens=args.max_new_tokens, requested_concurrency=args.concurrency,
                  inference_memory_gb=args.inference_memory_gb,
                  prefill_chunk_size=args.prefill_chunk_size, phases=phases)
    try:
        checkpoint = getattr(args, f'resume_{arm}')
        print(f'PROBE {arm}: restore {checkpoint} (no input hashing)', flush=True)
        state = torch.load(checkpoint / 'trainer.pt', map_location='cpu', weights_only=True)
        manifest = json.loads((checkpoint / 'checkpoint.json').read_text())
        if (state.get('format_version') != 1 or manifest.get('format_version') != 1
                or state['step'] != manifest['step'] or state['policy_version'] != manifest['policy_version']
                or state['config']['backend'] != arm):
            raise ValueError('checkpoint metadata/backend mismatch')
        cfg = dict(state['config'])
        if cfg.get('beta', 0) != 0 or cfg.get('epochs', 1) != 1 or not cfg.get('gradient_checkpointing'):
            raise ValueError('probe expects the established zero-KL, one-epoch checkpointed training profile')
        cfg.update(model=str(args.model), backend=arm, rollout_batch_size=args.concurrency,
                   inference_memory_gb=args.inference_memory_gb, prefill_chunk_size=args.prefill_chunk_size,
                   max_model_len=args.max_model_len, controller_model=args.controller_model, profile_dir=None)
        config = SimpleNamespace(**cfg)
        stage = 'training_model'
        print(f'PROBE {arm}: load FP32 training model', flush=True)
        model = AutoModelForCausalLM.from_pretrained(checkpoint / 'model', torch_dtype=torch.float32).to('cuda').eval()
        if model.config.attention_dropout != 0:
            raise ValueError('memory profile requires zero attention dropout')
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        tokenizer = AutoTokenizer.from_pretrained(checkpoint / 'model')
        prompts = [chat_tokens(tokenizer, r['messages'], thinking=not cfg.get('no_thinking', False))
                   for r in load_examples(args.data)]
        prompt = max(prompts, key=len)
        del prompts
        if len(prompt) + args.max_new_tokens + cfg['draft_length'] + 1 > args.max_model_len:
            raise ValueError('longest dataset prompt plus full response exceeds context capacity')
        report.update(checkpoint=str(checkpoint), resumed_step=state['step'], prompt_tokens=len(prompt),
                      group_size=cfg['group_size'], prompts_per_production_step=cfg['prompts_per_step'])
        stage = 'inference_engine'
        print(f'PROBE {arm}: native engine with max {args.concurrency} requests', flush=True)
        backend = create_rollout_backend(config, state['policy_version'])
        backend.update_policy(model.state_dict(), state['policy_version'])
        native = backend.inference._engine
        report['kv_pool_tokens'] = native.runtime['kv_pool'].capacity
        report['required_full_batch_kv_tokens_with_headroom'] = args.concurrency * (
            len(prompt) + args.max_new_tokens + cfg['draft_length'] + 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=0)
        print(f'PROBE {arm}: restore real Adam moments onto GPU', flush=True)
        optimizer.load_state_dict(state['optimizer'])
        if len(optimizer.state) != sum(1 for _ in model.parameters()):
            raise ValueError('checkpoint lacks complete initialized Adam state')
        del state

        def backward_and_update(label):
            torch.cuda.reset_peak_memory_stats()
            # Simulate the already allocated gradients of later responses in a
            # 64-response accumulation, using one maximum-length response.
            for parameter in model.parameters():
                parameter.grad = torch.zeros_like(parameter)
            model.train()
            response = (prompt[-1],) * args.max_new_tokens
            (-response_logprobs(model, prompt, response, cfg['temperature'], amp=True).mean()).backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'], error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            model.eval()
            backend.update_policy(model.state_dict(), f'memory-probe-{label}')
            phases.append(memory_snapshot(torch, label))
            report[label + '_grad_norm'] = norm.item()

        stage = 'maximum_length_backward_before_generation'
        print(f'PROBE {arm}: maximum-length backward/update with resident engine and Adam', flush=True)
        backward_and_update(stage)
        write_report(report_path, dict(report, stage=stage))

        # EOS is intentionally ignored ONLY in this scoped fixture, so all
        # eight requests fill their KV reservations. Neither scheduling nor
        # sampling/verification is replaced. Text/rewards are not evaluated.
        from serve.scheduler.scheduler import BaseScheduler
        init, admit, run = BaseScheduler.__init__, BaseScheduler.admit_requests, native._run
        observed = 0
        def fixture_init(scheduler, *a, **kw):
            init(scheduler, *a, **kw)
            scheduler.eos_token_id = []
        def observe_admission(scheduler, *a, **kw):
            nonlocal observed
            result = admit(scheduler, *a, **kw)
            observed = max(observed, len(scheduler.active_requests))
            return result
        def fixture_run(*a, **kw):
            result = run(*a, **kw)
            native.runtime['eos_token_ids'] = []
            return result
        stage = 'full_length_concurrent_generation'
        print(f'PROBE {arm}: {args.concurrency} full {args.max_new_tokens}-token responses; EOS disabled for memory stress', flush=True)
        torch.cuda.reset_peak_memory_stats()
        with patch.object(BaseScheduler, '__init__', fixture_init), \
             patch.object(BaseScheduler, 'admit_requests', observe_admission), \
             patch.object(native, '_run', fixture_run):
            batch = backend.inference.generate({'memory-fixture': prompt}, args.concurrency,
                                               max_new_tokens=args.max_new_tokens,
                                               temperature=cfg['temperature'], seed=2026)
        responses = batch.outputs['memory-fixture']
        report.update(observed_concurrency=observed, responses=len(responses),
                      output_tokens=sum(len(r.response_token_ids) for r in responses))
        phases.append(memory_snapshot(torch, stage))
        write_report(report_path, dict(report, stage=stage))
        stage = 'maximum_length_backward_after_generation'
        print(f'PROBE {arm}: repeat backward/update after generation allocations', flush=True)
        backward_and_update(stage)
        issues = verdict(phases, observed=observed, requested=args.concurrency,
                         responses=report['responses'], response_tokens=report['output_tokens'],
                         token_limit=args.max_new_tokens, minimum_free=args.min_free_gib)
        report.update(passed=not issues, issues=issues, stage='complete')
    except Exception as error:
        traceback.print_exc()
        report.update(stage=stage, error=f'{type(error).__name__}: {error}')
    finally:
        write_report(report_path, report)
        if backend is not None:
            try:
                backend.close()
            except Exception:
                traceback.print_exc()
    print(json.dumps(report), flush=True)
    return 0 if report['passed'] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    for arm in ARMS:
        parser.add_argument(f'--resume-{arm}', type=Path)
    parser.add_argument('--backends', nargs='+', choices=ARMS, default=list(ARMS))
    parser.add_argument('--controller-model', type=Path, required=True)
    parser.add_argument('--concurrency', type=int, default=8)
    parser.add_argument('--max-new-tokens', type=int, default=4096)
    parser.add_argument('--max-model-len', type=int, default=8192)
    parser.add_argument('--inference-memory-gb', type=float, default=8)
    parser.add_argument('--prefill-chunk-size', type=int, default=64)
    parser.add_argument('--min-free-gib', type=float, default=1)
    parser.add_argument('--worker', choices=ARMS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    for arm in ((args.worker,) if args.worker else args.backends):
        if getattr(args, f'resume_{arm}') is None:
            parser.error(f'--resume-{arm} is required when probing {arm}')
    if min(args.concurrency, args.max_new_tokens, args.max_model_len, args.prefill_chunk_size) < 1:
        parser.error('request and token counts must be positive')
    if args.inference_memory_gb <= 0 or args.min_free_gib < 0:
        parser.error('invalid memory budget/margin')
    if args.worker:
        return worker(args)
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    original = list(sys.argv[1:] if argv is None else argv)
    for arm in args.backends:
        directory = args.out / arm
        directory.mkdir()
        print(f'PROBE stage: isolated worker {arm}', flush=True)
        with (directory / 'stdout.log').open('w') as stdout, (directory / 'stderr.log').open('w') as stderr:
            process = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), *original, '--worker', arm],
                                     stdout=stdout, stderr=stderr)
        result = directory / 'summary.json'
        results[arm] = json.loads(result.read_text()) if result.exists() else dict(passed=False, error='worker exited without summary')
        if process.returncode != 0:
            results[arm]['passed'] = False
        results[arm]['worker_exit_code'] = process.returncode
        write_report(args.out / 'summary.json', dict(passed=False, status='running', backends=results))
        print(f'PROBE {arm}: passed={results[arm]["passed"]}; see {directory}', flush=True)
    passed = all(r['passed'] for r in results.values())
    report = dict(passed=passed, status='complete', scope='synthetic_gpu_memory_stress_only', backends=results,
                  limitation='One full-length concurrency fixture and two backward/update passes per backend; not an overnight guarantee or exactness test.')
    write_report(args.out / 'summary.json', report)
    print(json.dumps(report), flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
