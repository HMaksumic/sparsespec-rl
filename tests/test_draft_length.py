"""sparsespec_rl.controller.draft_length: per-position acceptance, the k cost model and the anchored k rule."""

from __future__ import annotations

import random

import pytest

from sparsespec_rl.controller.draft_length import (MEASURED_Q, DraftLengthController, KCausalityError, KConfig,
                                                   KCostModel, KModel, PositionAcceptance, extrapolate_q,
                                                   hist_from_counter)
from sparsespec_rl.types import WorkloadState


def state(w, b=256, ctx=3000):
    return WorkloadState(round_index=w, batch_size=b, kv_tokens=b * ctx, contexts=(ctx,) * b)


def hist(q, k, n, rng):
    """n verifications of k drafts, position i accepted with probability q[i] given i-1 was."""
    out: dict = {}
    for _ in range(n):
        a = 0
        while a < k and rng.random() < q[a]:
            a += 1
        out[(k, a)] = out.get((k, a), 0) + 1
    return out


def run(ctrl, q, k_engine, windows, rng, n=600, start=0):
    decisions = []
    for w in range(start, start + windows):
        decisions.append(ctrl.decide(state(w), 0.05))
        ctrl.observe(w, hist(q, k_engine, n, rng))
    return decisions


def test_extrapolation_continues_the_measured_decline():
    q = extrapolate_q(MEASURED_Q)
    assert len(q) == 15 and q[:6] == MEASURED_Q
    assert all(a > b for a, b in zip(q[5:], q[6:])) and min(q) >= 0.5


def test_position_acceptance_counts_reached_and_accepted_positions():
    acc = PositionAcceptance([0.5] * 6, measured_positions=6, prior_weight=0.0, halflife=0)
    # 6 drafted, first 2 accepted: positions 1-3 reached, 1-2 accepted; all 6 accepted: 1-6 reached and accepted
    acc.observe({(6, 2): 1, (6, 6): 1}, max_drafted=6)
    assert acc.reached == [2, 2, 2, 1, 1, 1] and acc.accepted == [2, 2, 1, 1, 1, 1]
    assert acc.q(2) == pytest.approx(0.5) and acc.q(3) == pytest.approx(1.0)
    # a batch total (12 drafted by two requests at k = 6) cannot be split into positions
    acc.observe({(12, 9): 3}, max_drafted=6)
    assert acc.ignored == 3 and acc.reached[0] == 2


def test_tau_matches_the_survival_sum():
    acc = PositionAcceptance([0.9, 0.8, 0.5], measured_positions=3)
    assert acc.tau(3) == pytest.approx(1 + 0.9 + 0.72 + 0.36)
    assert acc.tau(3, lower=[2]) < acc.tau(3) < acc.tau(3, upper=[2])


def test_cost_model_spreads_verification_over_longer_cycles():
    cost = KCostModel()
    # with the same tau, a longer cycle verifies the full KV less often per iteration -> cheaper iterations
    assert cost.iteration_time(10, 256, 256 * 192, 256 * 6000) < cost.iteration_time(6, 256, 256 * 192, 256 * 6000)
    # the paper-shape prediction: k = 8 beats k = 6 and k = 4 is well behind (fit: +3-5%, -10%)
    c = DraftLengthController(k_engine=6)
    p = c.decide(state(0, ctx=6000), 0.05).predicted
    assert p["k=8"] > p["k=6"] > p["k=4"] and p["k=4"] / p["k=6"] < 0.95


def test_no_promotion_on_the_prior_alone():
    rng = random.Random(0)
    c = DraftLengthController(k_engine=6)
    # observed positions 1-6 agree with the prior; 7+ were never drafted, so k > 6 has no evidence
    ds = run(c, MEASURED_Q, 6, 30, rng)
    assert {d.k for d in ds} == {6} and c.stats()["switches"] == 0


def test_promotes_after_confirm_windows_when_late_positions_are_good():
    rng = random.Random(1)
    c = DraftLengthController(k_engine=12)
    ds = run(c, [0.95] * 12, 12, 20, rng)
    reasons = [d.reason for d in ds]
    first = reasons.index("promote")
    assert reasons[first - c.config.confirm + 1:first] == ["confirming"] * (c.config.confirm - 1)
    assert ds[first].k > 6 and all(d.k == ds[first].k for d in ds[first:])
    assert c.stats()["q_estimate"][11] > 0.93


def test_promotes_down_when_acceptance_collapses_and_reverts_when_it_recovers():
    rng = random.Random(2)
    c = DraftLengthController(KModel(), KConfig(cooldown=4), k_engine=6)
    ds = run(c, [0.6] * 6, 6, 30, rng, n=1500)
    assert ds[-1].k == 4 and any(d.reason == "promote" for d in ds)
    ds = run(c, [0.97] * 6, 6, 40, rng, n=1500, start=30)
    reasons = [d.reason for d in ds]
    assert "revert" in reasons
    i = reasons.index("revert")
    assert ds[i].k == 6 and all(d.reason == "default" for d in ds[i + 1:i + 1 + 4])  # cooldown holds the default
    # at 0.97 even the pessimistic bound on the extrapolated positions 7-8 clears the margin: it may go longer
    assert ds[-1].k >= 6


def test_small_batches_hold_the_last_choice():
    c = DraftLengthController(k_engine=6)
    assert c.decide(state(0, b=4), 0.05) == (6, "hold", {})


def test_causality_is_enforced():
    c = DraftLengthController(k_engine=6)
    with pytest.raises(KCausalityError):
        c.observe(0, {})
    c.decide(state(0), 0.05)
    with pytest.raises(KCausalityError):
        c.decide(state(0), 0.05)
    c.observe(0, {})
    with pytest.raises(KCausalityError):
        c.observe(0, {})


def test_config_validation():
    with pytest.raises(ValueError):
        KConfig(candidates=(4, 8), default=6)
    with pytest.raises(ValueError):
        KConfig(candidates=(6, 16))
    with pytest.raises(ValueError):
        KConfig(margin=0.01, stay_margin=0.02)
    assert KConfig(candidates=(8, 6, 6, 4)).candidates == (4, 6, 8)


def test_model_round_trips_and_histogram_keys_parse(tmp_path):
    m = KModel(cost=KCostModel(e=1e-6), prior_q=(0.9, 0.8), measured_positions=2, source="t")
    m.save(tmp_path / "k.json")
    m2 = KModel.load(tmp_path / "k.json")
    assert m2 == m and len(m2.prior_q) == 15 and m2.prior_q[:2] == (0.9, 0.8)
    assert hist_from_counter({"6:4": 3, "6:6": 1}) == {(6, 4): 3, (6, 6): 1}
