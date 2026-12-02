#!/usr/bin/env python3
"""GPU inference handoff, calibration, interleaved benchmarks, and correctness suite.

Run through slurm/inference.sbatch on ORCD. Every worker is a fresh process because
SparseSpec's cache metadata is process-global. No training or weight transport.

Flow: CLI command -> experiment coordinator -> launch() -> private _worker ->
shared inference API. All children run inside the same allocation; none submit
Slurm jobs. validate is the one correctness suite, profile/benchmark collect
measurements, and example demonstrates the trainer-facing API.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

# Keep CLI help and CPU tooling usable before installing the editable package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sparsespec_rl.inference import create_inference_backend
from sparsespec_rl.controller.adaptive import AdaptiveConfig
from sparsespec_rl.inference.profiling import (
    calibration, profile_rows, summarize_request_timings, summarize_trials,
)
from sparsespec_rl.records import ProfileRecord, write_records
from sparsespec_rl.results import run_metadata, write_json
from sparsespec_rl.types import DENSE, Decision

MODES = ('sparsespec_dense', 'sparsespec_fixed', 'sparsespec_adaptive', 'vllm')


class TransitionPolicy:
    """Test-only policy forcing three sparse budgets and dense decoding.

    This exercises scheduler transitions; production uses the existing calibrated
    AdaptiveController. Each request follows its own cycle via current_budget.
    """
    name = 'transition-test'

    def __init__(self):
        self.index = 0
        self.observations = 0

    def decide(self, state):
        budget = (0.03, 0.10, 0.20, DENSE)[self.index % 4]
        self.index += 1
        return Decision(budget, 'transition-test')

    def decide_native_window(self, state, current_budget):
        return Decision({None: .03, .03: .10, .10: .20, .20: DENSE, DENSE: .03}[current_budget],
                        'transition-test')

    def observe_native_window(self, window):
        self.observations += 1


def make_prompts(tokenizer, *, batch_size, context_tokens):
    """Make exact-length controlled token inputs for comparable engineering runs."""
    if batch_size < 1 or context_tokens < 1:
        raise ValueError('batch size and context length must be positive')
    base = tokenizer.encode('Read this passage carefully. The quick brown fox jumps over the lazy dog. ',
                            add_special_tokens=False)
    if not base:
        raise ValueError('tokenizer produced an empty workload')
    return {str(i): (base * (context_tokens // len(base) + 1))[:context_tokens]
            for i in range(batch_size)}


def tokens(batch):
    """Extract grouped vocabulary IDs for JSON reports and exact greedy comparison."""
    return {str(key): [c.response_token_ids for c in group] for key, group in batch.outputs.items()}


def engine_config(mode, config):
    """Translate shared experiment options into each backend's supported keywords."""
    if mode == 'vllm':
        return dict(max_model_len=config.get('max_model_len', 4096),
                    gpu_memory_utilization=config.get('vllm_memory_utilization', .25))
    kwargs = dict(max_model_len=config.get('max_model_len', 4096),
                  budget_ratio=config.get('budget', .05), trace=config.get('trace', False),
                  max_mem_per_rank=config.get('sparsespec_kv_gib', 8),
                  cohort=config.get('cohort', False), async_cpu=config.get('async_cpu', False))
    if mode == 'sparsespec_adaptive':
        if config.get('transitions'):
            kwargs['controller'] = TransitionPolicy()
        else:
            kwargs['controller_profile'] = config['controller_profile']
    return kwargs


def check_batch(batch, prompts, samples, maximum):
    """Check the caller-facing group/length/termination contract for one batch."""
    if list(batch.outputs) != list(prompts):
        raise AssertionError('input/output group ordering changed')
    if any(len(group) != samples for group in batch.outputs.values()):
        raise AssertionError('wrong sample count')
    for group in batch.outputs.values():
        for c in group:
            if not 0 < len(c.response_token_ids) <= maximum:
                raise AssertionError('invalid response length')
            if c.finish_reason not in ('eos', 'length'):
                raise AssertionError('invalid finish reason')


def worker(config):
    """Own one resident engine for warmup, measured calls, and optional A/B checks.

    Used by all experiment commands. Backend changes happen in other processes;
    repeated generate/load_weights calls here must reuse this engine instance.
    """
    print('Stage: import torch/tokenizer', flush=True)
    import torch
    from transformers import AutoTokenizer
    print('Torch:', torch.__version__, 'CUDA:', torch.version.cuda,
          'ABI:', torch._C._GLIBCXX_USE_CXX11_ABI, flush=True)
    model, mode = config['model'], config['mode']
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    print('Stage: construct', mode, 'model:', model, flush=True)
    engine = create_inference_backend(mode, model, **engine_config(mode, config))
    rows = []
    try:
        cells = config.get('cells', [[config.get('batch_size', 2), config.get('context_tokens', 64)]])
        # Cross batch sizes and contexts without reconstructing the engine. Samples
        # expand each prompt into G requests; b counts prompt groups, not requests.
        for b, context in cells:
            prompts = make_prompts(tokenizer, batch_size=b, context_tokens=context)
            samples, maximum = config.get('samples', 2), config.get('max_new_tokens', 64)
            # Save warmup separately so JIT/graph startup does not masquerade as
            # steady generation throughput. Cold initialization is recorded too.
            warmups = []
            print('Stage: warmup', dict(batch=b, context=context), flush=True)
            for _ in range(config.get('warmup', 1)):
                warm = engine.generate(prompts, samples, max_new_tokens=maximum, temperature=0, seed=7)
                warmups.append(warm.metrics['wall_s'])
            for trial in range(config.get('trials', 1)):
                print('Stage: measured generation', trial, flush=True)
                feedback_start = engine._engine.controller.observations if config.get('transitions') else 0
                batch = engine.generate(prompts, samples, max_new_tokens=maximum,
                                        temperature=config.get('temperature', 0), seed=7 + trial)
                check_batch(batch, prompts, samples, maximum)
                rows.append(dict(mode=mode, batch_size=b, context_tokens=context, trial=trial,
                                 tokens=tokens(batch), metrics=summarize_request_timings(batch.metrics),
                                 warmup_wall_s=warmups, cold_model_load_s=batch.metrics.get('model_load_s'),
                                 finish_reasons={key: [c.finish_reason for c in group]
                                                 for key, group in batch.outputs.items()}))
        if config.get('validate'):
            # Per-backend correctness stage. The outer validate() coordinator also
            # compares against fresh B, dense decoding, and controller transitions.
            from sparsespec_rl.inference.weights import read_weights
            def generate(temperature=0):
                batch = engine.generate(prompts, samples, max_new_tokens=maximum,
                                        temperature=temperature, seed=7)
                check_batch(batch, prompts, samples, maximum)
                return batch
            original = tokens(generate())
            print('Original greedy tokens:', json.dumps(original), flush=True)
            # Distinct prompts and a duplicate under another key exercise routing,
            # sample grouping, and greedy equivalence with individual requests.
            api_prompts = {key: tokenizer.apply_chat_template(
                [{'role': 'user', 'content': text}], tokenize=True,
                add_generation_prompt=True, enable_thinking=False)
                for key, text in [('add', 'What is 2 + 3? Reply with just the number.'),
                                  (9, 'What is 17 * 23? Reply with just the number.'),
                                  ('duplicate', 'What is 2 + 3? Reply with just the number.')]}
            grouped = engine.generate(api_prompts, samples, max_new_tokens=maximum, temperature=0, seed=7)
            check_batch(grouped, api_prompts, samples, maximum)
            for key, prompt in api_prompts.items():
                single = engine.generate({key: prompt}, max_new_tokens=maximum, temperature=0, seed=7)
                if any(c.response_token_ids != single.outputs[key][0].response_token_ids
                       for c in grouped.outputs[key]):
                    raise AssertionError(f'grouped greedy output differs for prompt {key}')
            print('Stage: repeat greedy / stochastic / limits / EOS', flush=True)
            if tokens(generate()) != original:
                raise AssertionError('repeated greedy batch changed')
            for seed in (11, 23, 37):
                # Check valid sampled outputs, not identical strings across engines
                # whose RNG streams and speculative acceptance paths can differ.
                stochastic = engine.generate(prompts, samples, max_new_tokens=maximum,
                                             temperature=.6, seed=seed)
                check_batch(stochastic, prompts, samples, maximum)
            short = engine.generate(prompts, samples, max_new_tokens=1, temperature=0, seed=7)
            check_batch(short, prompts, samples, 1)
            eos_prompt = {'eos': tokenizer.apply_chat_template(
                [{'role': 'user', 'content': 'Reply with just the number 5.'}],
                tokenize=True, add_generation_prompt=True, enable_thinking=False)}
            eos = engine.generate(eos_prompt, 1, max_new_tokens=64, temperature=0, seed=7)
            if eos.outputs['eos'][0].finish_reason != 'eos':
                raise AssertionError(f'short-answer EOS fixture did not terminate: {tokens(eos)}')
            print('Stage: load B and generate', flush=True)
            ack_b = engine.load_weights(config['changed_model'])
            changed = tokens(generate())
            print('Updated B tokens:', json.dumps(changed), flush=True)
            if changed == original:
                raise AssertionError('updated weights did not change generation')
            if any(t != 0 for group in changed.values() for response in group for t in response):
                # The controlled zero-final-normalization fixture has a known
                # greedy outcome; a merely different output is insufficient evidence.
                raise AssertionError('zero final normalization did not reach the inference model')
            print('Stage: restore A and generate', flush=True)
            ack_a = engine.load_weights(read_weights(model))
            if tokens(generate()) != original:
                raise AssertionError('restoring A did not restore greedy tokens')
            result = dict(original=original, changed=changed, weight_loads=[ack_b, ack_a])
        else:
            result = {}
        if config.get('transitions'):
            result['controller_feedback'] = engine._engine.controller.observations - feedback_start
    finally:
        # A shutdown failure must prevent this worker from writing a passing result.
        print('Stage: close', mode, flush=True)
        engine.close()
    return dict(passed=True, rows=rows, **result)


def launch(config, directory, label):
    """Run one isolated engine/probe and preserve its config, logs, and result.

    This is local process isolation within the existing GPU allocation, not a new
    scheduler submission. A native abort bypasses Python exceptions, so the parent
    converts exit status/missing output into explicit failure evidence.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    config_file, report = directory / f'{label}.config.json', directory / f'{label}.json'
    if any((directory / f'{label}{suffix}').exists() for suffix in ('.config.json', '.json', '.out', '.err')):
        raise FileExistsError(f'refusing to overwrite evidence for {label}')
    config_file.write_text(json.dumps(config, indent=2))
    print(f'Stage: {label}', flush=True)
    with (directory / f'{label}.out').open('w') as out, (directory / f'{label}.err').open('w') as err:
        # Kill the whole worker process group on timeout.
        command = [sys.executable, '-u', '-X', 'faulthandler', str(Path(__file__).resolve()), '_worker',
                   '--config', str(config_file.resolve()), '--report', str(report.resolve())]
        # subprocess stdout/stderr redirection also covers vLLM worker processes.
        process = subprocess.Popen(command, stdout=out, stderr=err, start_new_session=True)
        try:
            status = process.wait(timeout=config.get('timeout', 1200))
        except subprocess.TimeoutExpired:
            import signal
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            status = 124
    if status != 0 or not report.exists():
        # Preserve a Python error if the child wrote one. A crash/timeout may leave
        # only stdout/stderr, which still need a failed report and native exit code.
        try:
            existing = json.loads(report.read_text()) if report.exists() else {}
        except json.JSONDecodeError:
            existing = {}
        result = dict(existing, passed=False, exit_code=status, stdout=str(directory / f'{label}.out'),
                      stderr=str(directory / f'{label}.err'))
        report.write_text(json.dumps(result, indent=2))
        print(f'Failed: {label}; exit={status}; see {result["stderr"]}', flush=True)
        return result
    return json.loads(report.read_text())


def common_config(args):
    """Build JSON-serializable worker options shared across experiment commands."""
    return dict(model=str(Path(args.model).resolve()), max_new_tokens=args.max_new_tokens,
                samples=args.samples, controller_profile=getattr(args, 'controller_profile', None),
                batch_size=args.batch_size, context_tokens=args.context_tokens,
                max_model_len=args.max_model_len,
                trace=getattr(args, 'trace', False),
                sparsespec_kv_gib=getattr(args, 'sparsespec_kv_gib', 8),
                vllm_memory_utilization=getattr(args, 'vllm_memory_utilization', .25))


def profile(args):
    """Measure fixed/dense cohorts, then fit the existing controller's calibration.

    Each budget gets its own process; workload cells/trials share that process's
    resident engine. Mixed native events are never converted into phase-cost rows.
    """
    # Independent B/context variation lets the fit distinguish their cost effects.
    cells = [[b, context] for b in args.batch_sizes for context in args.context_lengths]
    all_rounds, records, reports = [], [], []
    meta = run_metadata(seed=7, checkpoint_id=args.model, config=vars(args))
    for budget in [DENSE, *args.budgets]:
        mode = 'sparsespec_dense' if budget == DENSE else 'sparsespec_fixed'
        config = dict(common_config(args), mode=mode, cohort=True, cells=cells,
                      budget=.05 if budget == DENSE else budget, trials=args.trials)
        label = f'profile-{budget}'
        report = launch(config, args.out, label)
        reports.append(report)
        if not report['passed']:
            continue
        for i, row in enumerate(report['rows']):
            rounds = profile_rows(row['metrics'])
            all_rounds.extend(rounds)
            records.extend(ProfileRecord(f'{label}-{i}', args.model, 7 + row['trial'], r) for r in rounds)
    write_records(args.out / 'rounds.csv', records)
    passed = all(r['passed'] for r in reports)
    if passed:
        print('Stage: calibrate phase costs and tau', flush=True)
        try:
            measured_cells = {(row['batch_size'], row['context_tokens'])
                              for report in reports for row in report['rows']
                              if row['metrics'].get('profile_rounds')}
            payload = calibration(all_rounds, k=6, budgets=args.budgets, meta=meta,
                                  cells=measured_cells)
        except ValueError as error:
            write_json(args.out / 'summary.json', dict(passed=False, error=str(error), rounds=len(all_rounds)), meta)
            return False
        (args.out / 'calibration.json').write_text(json.dumps(payload, indent=2, default=str))
        from sparsespec_rl.analysis.cells import headroom, trajectory_weights
        try:
            # Weight comparable cells by the observed dense trajectory. Missing
            # shared coverage is reported as unavailable, not as zero headroom.
            dense = [r for r in all_rounds if r.budget == DENSE]
            estimate = headroom(all_rounds, weights=trajectory_weights(dense))
            estimate['available'] = True
        except ValueError as error:
            estimate = dict(available=False, reason=str(error))
        write_json(args.out / 'headroom.json', estimate, meta)
    write_json(args.out / 'summary.json', dict(passed=passed, calibration=str(args.out / 'calibration.json'),
                                               rounds=len(all_rounds)), meta)
    return passed


def benchmark(args):
    """Compare measured warm API calls, retaining raw outputs, spread, and failures.

    This measures inference rollout generation, not end-to-end GRPO training.
    Default memory reservations differ across backends and remain labeled as such.
    """
    rows, failures = [], []
    for trial in range(args.trials):
        # Rotate order so warming/thermal effects do not always favour one mode.
        order = args.modes[trial % len(args.modes):] + args.modes[:trial % len(args.modes)]
        for mode in order:
            config = dict(common_config(args), mode=mode)
            report = launch(config, args.out, f'{trial}-{mode}')
            if report['passed']:
                rows.extend(report['rows'])
            else:
                failures.append(dict(mode=mode, trial=trial, **report))
    write_json(args.out / 'summary.json', dict(passed=not failures, trials=rows,
        summary=summarize_trials(rows), failures=failures,
        scope='warm generation calls; cold model load and warmup excluded from throughput',
        memory_budgets_matched=False,
        unavailable_metrics=['per-phase vLLM latency', 'GPU switching time']),
        run_metadata(seed=7, checkpoint_id=args.model, config=vars(args)))
    return not failures


def changed_checkpoint(model, target):
    """Construct a fresh HF B checkpoint; never edit the user's original weights."""
    from safetensors.torch import save_file
    from sparsespec_rl.inference.weights import read_weights
    model, target = Path(model).resolve(), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    for file in model.iterdir():
        # Reuse immutable tokenizer/config files, but write a new complete weight
        # file. The source index cannot describe this new single-shard checkpoint.
        if file.suffix in ('.json', '.model', '.txt') and file.name != 'model.safetensors.index.json':
            (target / file.name).symlink_to(file)
    weights = read_weights(model)
    weights['model.norm.weight'] = weights['model.norm.weight'] * 0
    config = json.loads((model / 'config.json').read_text())
    if config.get('tie_word_embeddings'):
        # Store tied tensors once; the model constructor restores the alias using
        # its configuration. Duplicate shared storage is invalid for save_file().
        weights.pop('lm_head.weight', None)
    save_file({key: value.contiguous() for key, value in weights.items()}, str(target / 'model.safetensors'))


def validate(args):
    """GPU contracts: shared API across selected backends and controller integration."""
    reports, failures, blocked = {}, [], {}
    calibration_info = None
    # Stage 1: probe vLLM in a separate process so native startup failures do not
    # kill the whole allocation. Block only that backend and keep other evidence.
    if 'vllm' in args.modes and not getattr(args, 'skip_startup_probes', False):
        startup = launch(dict(common_config(args), mode='startup'), args.out, 'startup-vllm')
        reports['startup_vllm'] = startup
        if not startup['passed']:
            blocked['vllm'] = 'vLLM startup probes failed'
            failures.append(blocked['vllm'])
    if 'sparsespec_adaptive' in args.modes and not getattr(args, 'controller_profile', None):
        # Stage 2: obtain measured controller inputs here when the caller has none.
        # Use all default budgets but a small matrix; this is not a full benchmark.
        # Validation must be runnable in one allocation, without a previous profile job.
        largest = min(2048, args.max_model_len - args.max_new_tokens - 7)
        if largest < 2:
            raise ValueError('context limit leaves no room for validation calibration')
        small = min(256, max(1, largest // 2))
        calibration_args = SimpleNamespace(**vars(args))
        calibration_args.out = args.out / 'calibration'
        calibration_args.out.mkdir()
        calibration_args.batch_sizes, calibration_args.context_lengths = [1, 2], [small, largest]
        calibration_args.budgets, calibration_args.trials = list(AdaptiveConfig().budgets), 1
        calibrated = profile(calibration_args)
        calibration_info = dict(source='automatic', passed=calibrated,
                                path=str(calibration_args.out / 'calibration.json'))
        if calibrated:
            args.controller_profile = str((calibration_args.out / 'calibration.json').resolve())
        else:
            blocked['sparsespec_adaptive'] = 'adaptive calibration failed'
            failures.append(blocked['sparsespec_adaptive'])
    elif 'sparsespec_adaptive' in args.modes:
        calibration_info = dict(source='provided', path=args.controller_profile)
    # A persistent B load and a fresh constructor reading B must agree. Temporary
    # checkpoint storage is reclaimed even on validation failure.
    with tempfile.TemporaryDirectory(prefix='weights-B-', dir=args.out) as temp:
        # Native ModelArgs.element_size() parses the model-size suffix from the
        # directory name. Preserve the original basename inside the temp parent.
        changed_model = str(Path(temp) / Path(args.model).name)
        # Stage 3: compare live A->B->A with a fresh constructor reading B. Isolate
        # engines because native class metadata cannot be safely reset in-process.
        if any(mode not in blocked for mode in args.modes):
            changed_checkpoint(args.model, changed_model)
        for mode in args.modes:
            if mode in blocked:
                reports[mode] = dict(persistent={'passed': False, 'reason': blocked[mode]},
                                     fresh=None, fresh_B_equal=False)
                continue
            config = dict(common_config(args), mode=mode, validate=True, changed_model=changed_model)
            report = launch(config, args.out, f'validate-{mode}')
            fresh = launch(dict(common_config(args), mode=mode, model=changed_model),
                           args.out, f'fresh-B-{mode}')
            equal = report['passed'] and fresh['passed'] and report['changed'] == fresh['rows'][0]['tokens']
            reports[mode] = dict(persistent=report, fresh=fresh, fresh_B_equal=equal)
            if not equal:
                failures.append(f'{mode}: live B did not match fresh B, or worker failed')
    if 'sparsespec_adaptive' in args.modes:
        # Compare warm .10/.20 windows after the initial cold sparse window.
        # Long contexts keep both budgets above the native 128-token floor.
        config = dict(common_config(args), context_tokens=2048, batch_size=1,
                      samples=1, max_new_tokens=64, trials=1)
        transitions = launch(dict(config, mode='sparsespec_adaptive', transitions=True, trace=True),
                             args.out, 'controller-transitions')
        dense = launch(dict(config, mode='sparsespec_dense'), args.out, 'controller-dense')
        integration = dict(passed=False, transitions=transitions, dense=dense)
        if transitions['passed'] and dense['passed']:
            metrics = transitions['rows'][0]['metrics']
            windows = metrics['native_trace']
            reads = {budget: [n for w in windows if w['budget'] == budget and not w['cold_start']
                              for n in w['draft_kv_tokens']] for budget in (.10, .20)}
            integration['checks'] = dict(
                budget_switching=metrics['budget_switches'] >= 2,
                dense_execution=any(w['budget'] == DENSE and w['committed_tokens'] > 0
                                    and not w['draft_kv_tokens'] for w in windows),
                sparse_kv_changes=bool(reads[.10] and reads[.20])
                    and min(reads[.20]) > max(reads[.10]),
                controller_feedback=transitions['controller_feedback'] == len(windows) > 0,
                tokens_preserved=transitions['rows'][0]['tokens'] == dense['rows'][0]['tokens'])
            integration['passed'] = all(integration['checks'].values())
        reports['controller_integration'] = integration
        if not integration['passed']:
            failures.append('controller integration did not affect execution correctly; see checks')
    reference = reports.get('sparsespec_dense', {}).get('persistent', {})
    for mode in args.modes:
        candidate = reports[mode]['persistent']
        if reference.get('passed') and candidate.get('passed'):
            if reference['original'] != candidate['original']:
                failures.append(f'{mode}: greedy tokens differ from native dense reference')
    passed = not failures
    # Coverage and success are separate: requesting all modes can still fail, and
    # a passing subset must not be mistaken for the full system validation.
    write_json(args.out / 'summary.json', dict(passed=passed, failures=failures, reports=reports,
               scope='all_backends' if set(args.modes) == set(MODES) else 'selected_backends',
               requested_modes=args.modes, controller_profile=calibration_info),
               run_metadata(seed=7, checkpoint_id=args.model, config=vars(args)))
    return passed


def example(args):
    """Demonstrate two grouped calls and an optional trainer-supplied weight update.

    Usage example only: the real trainer owns reward/scoring, loss, optimization,
    versions, masks, and delivery of the full weights passed to load_weights().
    """
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompts = {key: tokenizer.apply_chat_template([{'role': 'user', 'content': text}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False)
        for key, text in {'multiply': 'What is 17 * 23? Reply with just the number.',
                          'add': 'What is 2 + 3? Reply with just the number.'}.items()}
    engine = create_inference_backend(args.mode, args.model, **engine_config(args.mode, common_config(args)))
    try:
        initial = engine.generate(prompts, args.samples, max_new_tokens=args.max_new_tokens,
                                  temperature=.6, seed=7)
        ack = engine.load_weights(args.weights) if args.weights else None
        repeated = engine.generate(prompts, args.samples, max_new_tokens=args.max_new_tokens,
                                   temperature=.6, seed=11)
        result = dict(passed=True, outputs=tokens(initial), second_outputs=tokens(repeated),
                      decoded={key: [tokenizer.decode(c.response_token_ids) for c in group]
                               for key, group in initial.outputs.items()},
                      metrics=summarize_request_timings(initial.metrics),
                      second_metrics=summarize_request_timings(repeated.metrics), weight_load=ack)
    finally:
        engine.close()
    write_json(args.out / 'example.json', result,
               run_metadata(seed=7, checkpoint_id=args.model, config=vars(args)))
    return True


def main(argv=None):
    """Dispatch public experiment commands or a private subprocess worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    private = sub.add_parser('_worker')
    private.add_argument('--config', type=Path, required=True)
    private.add_argument('--report', type=Path, required=True)
    for action in ('profile', 'benchmark', 'validate', 'example'):
        p = sub.add_parser(action)
        p.add_argument('--model', required=True)
        p.add_argument('--out', type=Path, required=True)
        p.add_argument('--controller-profile')
        p.add_argument('--batch-size', type=int, default=2)
        p.add_argument('--context-tokens', type=int, default=64)
        p.add_argument('--samples', type=int, default=2)
        p.add_argument('--max-new-tokens', type=int, default=64)
        p.add_argument('--max-model-len', type=int, default=4096)
        p.add_argument('--sparsespec-kv-gib', type=float, default=8)
        p.add_argument('--vllm-memory-utilization', type=float, default=.25)
        p.add_argument('--trace', action='store_true', help='save native windows and mixed forward events')
        p.add_argument('--trials', type=int, default=3)
        if action == 'profile':
            p.add_argument('--batch-sizes', type=int, nargs='+', default=[1, 4])
            p.add_argument('--context-lengths', type=int, nargs='+', default=[256, 2048, 3072])
            p.add_argument('--budgets', type=float, nargs='+', default=[.03, .05, .10, .20])
        elif action == 'example':
            p.add_argument('--mode', choices=MODES, default='sparsespec_fixed')
            p.add_argument('--weights', help='local full state_dict/checkpoint supplied by the trainer')
        else:
            p.add_argument('--modes', choices=MODES, nargs='+', default=list(MODES))
        if action == 'validate':
            # Used by the legacy diagnostic wrapper after it already ran these probes.
            p.add_argument('--skip-startup-probes', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.action == '_worker':
        # Internal launch() protocol. Startup probes need no resident
        # model; ordinary workers construct exactly one selected engine.
        config = json.loads(args.config.read_text())
        try:
            if config['mode'] not in (*MODES, 'startup'):
                raise ValueError('unknown worker mode')
            if config['mode'] == 'startup':
                from scripts.diagnose_vllm import startup_diagnostics
                result = startup_diagnostics(config['model'])
            else:
                result = worker(config)
        except Exception as error:
            # Native signals cannot be caught here; launch() handles those. Python
            # exceptions can retain their reason before the traceback goes to stderr.
            args.report.write_text(json.dumps(dict(passed=False, error=repr(error)), indent=2))
            raise
        write_json(args.report, result, run_metadata(seed=7, checkpoint_id=config['model'], config=config))
        return 0 if result['passed'] else 1
    if args.samples < 1 or args.trials < 1 or args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error('samples, trials, batch size, and output length must be positive')
    modes = args.modes if hasattr(args, 'modes') else [getattr(args, 'mode', None)]
    # Validation creates its own calibration. Performance/example commands require
    # an explicit profile so an adaptive run's measurement setup is reviewable.
    if args.action != 'validate' and 'sparsespec_adaptive' in modes and not args.controller_profile:
        parser.error('adaptive inference requires --controller-profile from the profile command')
    if len(set(modes)) != len(modes):
        parser.error('each backend may be selected only once')
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'summary.json').exists() or (args.out / 'example.json').exists():
        parser.error('choose a new output directory to preserve previous evidence')
    passed = globals()[args.action](args)
    print(json.dumps(dict(passed=passed, results=str(args.out)), indent=2), flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
