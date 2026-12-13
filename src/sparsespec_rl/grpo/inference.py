"""Trainer bookkeeping around the shared generate/load_weights API."""

from threading import RLock
from time import perf_counter

from .rollouts import Completion, Rollouts, validate_batch


class SharedAPIBackend:
    def __init__(self, inference, version, method):
        self.inference = inference
        self.policy_version = version
        self.method = method
        self.lock = RLock()
        self.valid_policy = True

    def generate(self, batch, generation):
        validate_batch(batch)
        with self.lock:
            if not self.valid_policy:
                raise RuntimeError('rollout policy is unavailable after a failed update')
            prompts, groups = {}, {}
            for prompt in batch:
                if prompt.prompt_id in prompts and prompts[prompt.prompt_id] != prompt.token_ids:
                    raise ValueError('a prompt ID must identify the same tokens within a batch')
                prompts[prompt.prompt_id] = prompt.token_ids
                groups.setdefault(prompt.prompt_id, []).append(prompt)
            sizes = {len(group) for group in groups.values()}
            if len(sizes) != 1:
                raise ValueError('shared rollout generation requires equal sample counts per prompt')
            start = perf_counter()
            result = self.inference.generate(
                prompts, num_samples=sizes.pop(), max_new_tokens=generation.max_new_tokens,
                temperature=generation.temperature, seed=generation.seed,
            )
            if result.outputs.keys() != groups.keys():
                raise RuntimeError('inference returned different prompt groups')
            mapped = {}
            for key, group in groups.items():
                if len(result.outputs[key]) != len(group):
                    raise RuntimeError('inference returned the wrong number of samples')
                for prompt, response in zip(group, result.outputs[key], strict=True):
                    tokens = tuple(response.response_token_ids)
                    if (not tokens or len(tokens) > generation.max_new_tokens
                            or min(tokens) < 0 or response.finish_reason not in ('eos', 'length')
                            or (response.finish_reason == 'length' and len(tokens) != generation.max_new_tokens)):
                        raise RuntimeError('inference returned an invalid committed completion')
                    mapped[prompt.rollout_id] = Completion(
                        key, prompt.rollout_id, tokens, response.finish_reason, self.policy_version)
            return Rollouts([mapped[p.rollout_id] for p in batch], perf_counter() - start,
                            self.method, tuple(result.metrics.get('budget_decisions', ())), result.metrics)

    def update_policy(self, state, version):
        with self.lock:
            self.valid_policy = False
            self.inference.load_weights(state)
            self.policy_version = version
            self.valid_policy = True

    def close(self):
        with self.lock:
            self.inference.close()


def create_rollout_backend(args, version):
    from ..inference import create_inference_backend

    modes = dict(dense='sparsespec_dense', fixed='sparsespec_fixed',
                 adaptive='sparsespec_adaptive', vllm='vllm')
    config = dict(max_model_len=args.max_model_len)
    total_samples = args.prompts_per_step * args.group_size
    limit = getattr(args, 'rollout_batch_size', None)
    concurrency = min(total_samples, limit) if limit is not None else total_samples
    if args.backend == 'vllm':
        config['gpu_memory_utilization'] = args.gpu_memory_utilization
        if limit is not None:
            config['max_num_seqs'] = concurrency
    else:
        config.update(budget_ratio=args.budget, spec_stride=args.draft_length,
                      max_batch_size=concurrency,
                      max_mem_per_rank=args.inference_memory_gb, num_min_budget=args.min_budget)
        if getattr(args, 'prefill_chunk_size', None) is not None:
            config['chunk_size'] = args.prefill_chunk_size
        if getattr(args, 'score_share', 1) > 1:
            config.update(score_share=args.score_share, score_share_own_first=args.score_share_own_first)
        if args.backend in ('fixed', 'adaptive'):
            from ..controller.base import FixedController
            from ..inference.window_integration import window_controller_factory

            factory = (window_controller_factory(
                args.controller_model, budget=args.budget, k=args.draft_length,
                minimum=args.min_budget, window=args.controller_window)
                if args.backend == 'adaptive' else lambda: FixedController(args.budget))
            config.update(window_controller_factory=factory, controller_window=args.controller_window,
                          async_cpu=True, profile_dir=args.profile_dir)
    engine = create_inference_backend(modes[args.backend], args.model, **config)
    return SharedAPIBackend(engine, version, args.backend)
