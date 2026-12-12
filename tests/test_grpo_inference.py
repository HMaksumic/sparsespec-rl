"""CPU contract tests for GRPO -> shared API -> resident engine."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sparsespec_rl.grpo.inference import SharedAPIBackend, create_rollout_backend
from sparsespec_rl.grpo.rollouts import Generation, Prompt
from sparsespec_rl.inference.backend import InferenceBackend, Response
from sparsespec_rl.inference.window_integration import window_control, window_controller_factory
from sparsespec_rl.controller.window import WindowModel


class Engine:
    def __init__(self):
        self.weights = 'A'
        self.calls = []
        self.closed = False

    def generate(self, prompts, max_tokens, temperature, seed):
        self.calls.append((prompts, seed, self.weights))
        return [Response([10 + i, 2], 'eos') for i, _ in enumerate(prompts)], {}

    def validate_weights(self, weights):
        pass

    def load_weights(self, weights):
        self.weights = weights['policy']

    def close(self):
        self.closed = True


def test_groups_order_versions_and_shared_weight_api():
    engine = Engine()
    backend = SharedAPIBackend(InferenceBackend(engine), 'A', 'adaptive')
    batch = [Prompt('a', 'a0', (3,)), Prompt('b', 'b0', (4,)),
             Prompt('a', 'a1', (3,)), Prompt('b', 'b1', (4,))]
    first = backend.generate(batch, Generation(4, 0.8, seed=2**32 - 1))
    assert [r.rollout_id for r in first.completions] == ['a0', 'b0', 'a1', 'b1']
    assert [r.token_ids[0] for r in first.completions] == [10, 12, 11, 13]
    assert all(r.policy_version == 'A' for r in first.completions)
    assert engine.calls[0] == ([[3], [3], [4], [4]], 2**32 - 1, 'A')
    # read_weights imports torch; isolate transport from optional GPU dependencies.
    with patch('sparsespec_rl.inference.weights.read_weights', side_effect=lambda state: state):
        backend.update_policy({'policy': 'B'}, 'B')
    second = backend.generate(batch, Generation(4, 0.8))
    assert all(r.policy_version == 'B' for r in second.completions)
    assert engine.calls[-1][-1] == 'B'
    backend.close()
    assert engine.closed


def test_failed_sync_blocks_rollouts_and_does_not_advance_version():
    api = SimpleNamespace(load_weights=lambda _: (_ for _ in ()).throw(RuntimeError('copy failed')))
    backend = SharedAPIBackend(api, 'A', 'fixed')
    with pytest.raises(RuntimeError, match='copy failed'):
        backend.update_policy({}, 'B')
    assert backend.policy_version == 'A'
    with pytest.raises(RuntimeError, match='failed update'):
        backend.generate([Prompt('a', 'a0', (1,))], Generation())


def test_diagram_calibration_settings(tmp_path):
    path = tmp_path / 'model.json'
    model = WindowModel([0.001, 0, 0, 0], {'s=0.03': 0.7, 's=0.05': 0.8},
                        k=6, cycle=8, window=8, num_min_budget=192)
    model.save(path)
    factory = window_controller_factory(path)
    assert factory().num_min_budget == 192
    model.num_min_budget = 128
    model.save(path)
    with pytest.raises(ValueError, match='KV floor'):
        window_controller_factory(path)


def test_window_hook_restores_scheduler_even_on_failure():
    class Scheduler:
        def __init__(self):
            pass

        def update_requests(self):
            pass

        def log_throughput_metrics(self, *args):
            pass

    original = dict(Scheduler.__dict__)
    with pytest.raises(RuntimeError, match='generation failed'):
        with window_control(Scheduler, lambda: None, window=8) as hooks:
            Scheduler()
            assert len(hooks) == 1
            assert hooks[0].window == 8
            raise RuntimeError('generation failed')
    assert dict(Scheduler.__dict__) == original


@pytest.mark.parametrize('mode', ['dense', 'fixed', 'adaptive', 'vllm'])
@pytest.mark.parametrize('limit', [None, 1, 8])
def test_backend_selection_uses_shared_factory(mode, limit, tmp_path):
    model = tmp_path / 'model.json'
    WindowModel([0.001, 0, 0, 0], {'s=0.03': 0.7, 's=0.05': 0.8},
                num_min_budget=192).save(model)
    args = SimpleNamespace(backend=mode, model='/model', max_model_len=4096,
                           gpu_memory_utilization=0.25, budget=0.05, draft_length=6,
                           prompts_per_step=2, group_size=4, inference_memory_gb=8,
                           min_budget=192, controller_window=8, controller_model=model, profile_dir=None)
    args.rollout_batch_size = limit
    args.prefill_chunk_size = 64
    with patch('sparsespec_rl.inference.create_inference_backend') as create:
        backend = create_rollout_backend(args, 'A')
    assert backend.inference is create.return_value
    assert create.call_args.args[0] == ('vllm' if mode == 'vllm' else f'sparsespec_{mode}')
    if mode == 'vllm' and limit:
        assert create.call_args.kwargs['max_num_seqs'] == limit
    elif mode != 'vllm':
        assert create.call_args.kwargs['max_batch_size'] == (limit or 8)
        assert create.call_args.kwargs['max_mem_per_rank'] == args.inference_memory_gb
        assert create.call_args.kwargs['chunk_size'] == 64
    assert create.call_args.kwargs['max_model_len'] == args.max_model_len
    if mode in ('fixed', 'adaptive'):
        assert create.call_args.kwargs['controller_window'] == 8
        assert create.call_args.kwargs['num_min_budget'] == 192
        assert create.call_args.kwargs['async_cpu'] is True


def test_fixed_training_installs_requested_score_sharing():
    args = SimpleNamespace(backend='fixed', model='/base', max_model_len=8192,
                           prompts_per_step=8, group_size=8, rollout_batch_size=4,
                           inference_memory_gb=6, budget=.05, draft_length=6, min_budget=192,
                           controller_window=8, profile_dir=None, prefill_chunk_size=64,
                           score_share=7, score_share_own_first=2)
    with patch('sparsespec_rl.inference.create_inference_backend') as create:
        create_rollout_backend(args, 'base')
    assert create.call_args.args[0] == 'sparsespec_fixed'
    assert create.call_args.kwargs['score_share'] == 7
    assert create.call_args.kwargs['score_share_own_first'] == 2
    assert create.call_args.kwargs['budget_ratio'] == .05
    assert create.call_args.kwargs['max_batch_size'] == 4
