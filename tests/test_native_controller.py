"""CPU checks for the shared API's real adaptive policy and native feedback."""

import json
import sys
from enum import Enum
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sparsespec_rl.controller.adaptive import AdaptiveConfig, AdaptiveController
from sparsespec_rl.controller.latency import LatencyModel, LinearCost
from sparsespec_rl.inference.controller_integration import ControllerIntegration
from sparsespec_rl.types import DENSE, WorkloadState


class Status(Enum):
    NORMAL = 0
    VERIFY = 1


def policy(**config):
    cost = LinearCost(.001, .0001, .000001)
    settings = dict(budgets=(.05,), allow_dense=False, k=2, explore_every=0)
    return AdaptiveController(LatencyModel(cost, cost, cost), AdaptiveConfig(**(settings | config)))


def request(rid=0):
    return SimpleNamespace(request_id=rid, token_ids=[10, 11, 12, 13],
                           len_input=4, len_output=100, len_kv_cache=3,
                           kv_cache_ptr=object(), status=Status.NORMAL)


def scheduler(*requests):
    return SimpleNamespace(active_requests=list(requests), eos_token_id=[99],
                           spec_cache_class=SimpleNamespace(MAX_LEN_SELECTED_KV_CACHE=6144),
                           spec_cache_args={'num_min_budget': 128})


def verify(bridge, sched, req, tokens, *, drafted=2, accepted=0):
    req.token_ids.extend(tokens)
    req.len_kv_cache = len(req.token_ids) - 1
    req.status = Status.VERIFY
    bridge.verified(sched, req, drafted, accepted)


def test_real_policy_learns_request_yield_without_inventing_phase_times():
    ctrl = policy(budgets=(.03, .05))
    ctrl.predict = lambda option, state: 1 if option == (.03 if ctrl._now == 0 else .05) else 10
    ctrl.observe = Mock(wraps=ctrl.observe)
    ctrl.latency.observe = Mock(side_effect=AssertionError('mixed phase time is unavailable'))
    bridge = ControllerIntegration(ctrl)
    req = request()
    sched = scheduler(req)
    assert bridge.boundary(sched, req) == .03
    verify(bridge, sched, req, [20, 21, 22], accepted=2)  # cold full-history window
    assert not ctrl.tau._bin
    context = bridge.pending[0]['context']
    before = ctrl.tau.estimate(.05, context, ctrl._now)
    bridge.switch_timing(req, .002)
    verify(bridge, sched, req, [23])  # warm full window: every draft rejected
    assert ctrl.tau.estimate(.05, context, ctrl._now) < before
    result = ctrl.observe.call_args.args[0]
    assert (result.batch_size, result.kv_tokens, result.committed_tokens) == (1, context, 1)
    assert result.t_switch_s == .002 and result.t_decide_s > 0
    assert ctrl._switch_est > 0 and ctrl._now == 2
    assert ctrl.observe.call_args.kwargs == dict(update_latency=False, update_yield=True)
    ctrl.latency.observe.assert_not_called()


@pytest.mark.parametrize('tokens,drafted,accepted', [
    ([30, 31], 1, 1),  # shortened draft cycle
    ([30, 99, 32], 2, 2),  # EOS clips the otherwise full yield
    ([30, 31, 32], 2, 2),  # length clips the otherwise full yield
])
def test_censored_windows_do_not_bias_yield(tokens, drafted, accepted):
    ctrl = policy()
    bridge = ControllerIntegration(ctrl)
    req = request()
    sched = scheduler(req)
    bridge.boundary(sched, req)
    verify(bridge, sched, req, [20, 21, 22], accepted=2)
    if tokens[-1] == 32 and 99 not in tokens:
        req.len_output = 5  # only two more committed tokens fit
    verify(bridge, sched, req, tokens, drafted=drafted, accepted=accepted)
    assert not ctrl.tau._bin
    assert ctrl._now == 2


def test_interleaved_requests_credit_their_own_windows_and_hide_drafts():
    ctrl = policy()
    ctrl.observe = Mock(wraps=ctrl.observe)
    bridge = ControllerIntegration(ctrl)
    first, second = request(0), request(1)
    sched = scheduler(first, second)
    bridge.boundary(sched, first)
    first.token_ids.extend([50, 51])  # unverified drafts cannot affect second's decision
    first.len_kv_cache += 2
    ctrl.decide = Mock(wraps=ctrl.decide)
    bridge.boundary(sched, second)
    state = ctrl.decide.call_args.args[0]
    assert state.contexts == (3, 3) and state.kv_tokens == 6
    verify(bridge, sched, second, [20], accepted=0)
    # Simulate retraction of the first request's drafts before its verification.
    del first.token_ids[-2:]
    verify(bridge, sched, first, [21, 22, 23], accepted=2)
    results = [call.args[0] for call in ctrl.observe.call_args_list]
    assert [(r.round_index, r.committed_tokens) for r in results] == [(1, 1), (0, 3)]
    assert ctrl._now == 2


def test_hysteresis_uses_the_request_budget_instead_of_another_requests_choice():
    ctrl = policy(budgets=(.03, .05), hysteresis=100)
    ctrl.predict = lambda option, state: 1 if option == .03 else 2
    ctrl._current = .03  # the most recent decision belonged to a different request
    bridge = ControllerIntegration(ctrl)
    req = request()
    req._ssrl_budget = .05
    assert bridge.boundary(scheduler(req), req) == .05
    assert ctrl.decide(WorkloadState(1, 1, 3), current_budget=None).budget == .03


def test_learning_survives_a_new_generation_bridge():
    ctrl = policy()
    bridge = ControllerIntegration(ctrl)
    req = request()
    sched = scheduler(req)
    bridge.boundary(sched, req)
    verify(bridge, sched, req, [20, 21, 22], accepted=2)
    verify(bridge, sched, req, [23])
    learned = ctrl.tau.estimate(.05, 6, ctrl._now)
    second_bridge = ControllerIntegration(ctrl)
    fresh_req = request()
    second_bridge.boundary(scheduler(fresh_req), fresh_req)
    assert ctrl._now == 2 and ctrl.tau.estimate(.05, 6, ctrl._now) == learned


def test_feedback_changes_only_later_native_decisions():
    def run(tokens, accepted):
        ctrl = policy()
        ctrl._overhead_alpha = 0.0  # keep host timer noise out of prediction comparisons
        bridge = ControllerIntegration(ctrl)
        req = request()
        sched = scheduler(req)
        bridge.boundary(sched, req)
        verify(bridge, sched, req, [20, 21, 22], accepted=2)
        # Record actual predictions from the decision already covering this window.
        before = dict(bridge.pending[0]['predicted'])
        verify(bridge, sched, req, tokens, accepted=accepted)
        return before, dict(bridge.pending[0]['predicted'])

    rejected, accepted = run([23], 0), run([23, 24, 25], 2)
    assert rejected[0] == accepted[0]
    assert rejected[1] != accepted[1]


def test_dense_feedback_closes_once_on_completion_and_skips_latency_updates():
    ctrl = policy()
    ctrl.decide = lambda state, **kw: SimpleNamespace(budget=DENSE, reason='test', predicted={})
    ctrl.observe = Mock(wraps=ctrl.observe)
    bridge = ControllerIntegration(ctrl, dense_steps=2)
    req = request()
    sched = scheduler(req)
    bridge.boundary(sched, req)
    req.token_ids.append(20)
    bridge.boundary(sched, req)
    assert not ctrl.observe.called
    req.token_ids.append(21)
    bridge.boundary(sched, req)
    assert ctrl.observe.call_args.args[0].dense_steps == 2
    req.token_ids.append(99)
    bridge.completed(sched, req)
    bridge.completed(sched, req)
    assert ctrl.observe.call_count == 2 and not bridge.pending
    assert ctrl._dense_last_seen == 1 and not ctrl.latency._corr


@pytest.mark.parametrize('adaptive_subclass', [False, True])
def test_custom_native_callbacks_keep_the_existing_contract(adaptive_subclass):
    custom = policy() if adaptive_subclass else SimpleNamespace()
    custom.decide_native_window = Mock(return_value=SimpleNamespace(budget=.05, reason='custom', predicted={}))
    custom.observe_native_window = Mock()
    bridge = ControllerIntegration(custom)
    req = request()
    sched = scheduler(req)
    bridge.boundary(sched, req)
    verify(bridge, sched, req, [20], accepted=0)
    custom.observe_native_window.assert_called_once()
    assert custom.observe_native_window.call_args.args[0].request_id == 0


def test_profile_loaded_controller_passes_shared_engine_construction(tmp_path, monkeypatch):
    from sparsespec_rl.inference import sparsespec

    profile = tmp_path / 'profile.json'
    profile.write_text(json.dumps(dict(
        schema=1, kind='gpu_synchronized_cohort', k=6, num_min_budget=128,
        budgets=[.03, .05, .10], meta={'gpus': [{'name': 'test-gpu'}]}, tau=[],
        costs={phase: dict(intercept=.001, per_request=.0001, per_kv_token=.000001)
               for phase in ('draft_step', 'verify', 'dense_step')})))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        cuda=SimpleNamespace(get_device_name=lambda: 'test-gpu')))
    monkeypatch.setitem(sys.modules, 'serve', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'serve.run', SimpleNamespace(run_inference=lambda native_hooks=None: None))
    monkeypatch.setattr(sparsespec, 'weight_schema', lambda path: ({'model.embed_tokens.weight': (100, 4)}, False))
    monkeypatch.setattr(sparsespec.SparseSpec, '_run', lambda self, requests: None)
    engine = sparsespec.SparseSpec('unused', mode='sparsespec_adaptive', controller_profile=profile)
    assert isinstance(engine.controller, AdaptiveController)
    bridge = ControllerIntegration(engine.controller)
    req = request()
    assert bridge.boundary(scheduler(req), req) in engine.controller.options


@pytest.mark.parametrize('kind', ['window', 'anchored'])
def test_incompatible_aggregate_controller_fails_before_loading_native_code(monkeypatch, kind):
    from sparsespec_rl.controller.anchored import AnchoredWindowController
    from sparsespec_rl.controller.window import WindowAdaptiveController, WindowModel
    from sparsespec_rl.inference.sparsespec import SparseSpec

    model = WindowModel([.001, 0, 0, 0], {'s=0.03': .7, 's=0.05': .8})
    ctrl = (WindowAdaptiveController(model, [.03, .05]) if kind == 'window'
            else AnchoredWindowController(model))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace())
    with pytest.raises(TypeError, match='requires AdaptiveController'):
        SparseSpec('unused', mode='sparsespec_adaptive', controller=ctrl)
