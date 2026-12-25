"""Offline checks of the shared scheduling decisions. All times are milliseconds."""

import numpy as np
import pytest

from queue_eval.scheduler import POLICIES, SERVICE, TICK, launch, recheck


@pytest.mark.parametrize(
    "policy,offset,checked",
    [
        ("serial", -1, False),  # Sentinel for actual completion.
        ("eager", 0, False),
        ("jit", 368, False),  # 1.18 * 404 = 476.72 ms, rounded up to a 480 ms lead.
        ("revalidation", 0, True),
        ("adaptive", 544, True),  # Start 404 ms before the checked skill ends.
    ],
)
def test_policy_decisions_at_dequeue(policy, offset, checked):
    assert (SERVICE, TICK) == (848, 4)
    decision = recheck(policy, 400, 1200, 2, 404, 0.5, 5000, 100)
    assert decision is checked
    delay = launch(policy, decision, 404, 0.5, 5000, 100, 1200, 2)
    assert type(delay) is int and delay == offset


@pytest.mark.parametrize("policy", POLICIES)
def test_broadcast_grid_matches_scalar_worker(policy):
    # Different axes for the latency prior and the observation history.
    latency = np.array([[400], [1000]])
    age = np.array([0, 124, 400, 900])
    rate = np.array([0.5, 0.5, 0.5, 0.0])
    remaining = np.array([4, 3, 2, 1])
    checked = recheck(policy, age, 1200, remaining, latency, rate, 3300, 100)
    offset = launch(policy, checked, latency, rate, 3300, 100, 1200, remaining)
    # A policy with constant output can return a scalar for the whole batch.
    checks = np.broadcast_to(checked, (2, 4))
    offsets = np.broadcast_to(offset, (2, 4))
    for i, j in np.ndindex(checks.shape):
        prior = int(latency[i, 0])
        n = int(remaining[j])
        r = float(rate[j])
        decision = recheck(policy, int(age[j]), 1200, n, prior, r, 3300, 100)
        assert decision is bool(checks[i, j])
        assert launch(policy, decision, prior, r, 3300, 100, 1200, n) == offsets[i, j]


def test_adaptive_lead_accounts_for_remaining_work_and_check_duration():
    # Two skills take 1696 ms. At 400 ms latency the slack boundaries are 60 and 400 ms.
    deadlines = 1200 + 2 * SERVICE + np.array([60, 64, 400, 404])
    offsets = launch("adaptive", False, 400, 0.5, deadlines, 100, 1200, 2)
    np.testing.assert_array_equal(offsets, [336, 376, 376, 448])
    assert launch("adaptive", False, 400, 0.5, deadlines[0], 100, 1200, 1) == 448
    # A paid check consumes the extra slack and shifts the end of the current skill.
    assert launch("adaptive", True, 400, 0.5, deadlines[-1], 100, 1200, 2) == 476


@pytest.mark.parametrize("policy", ["jit", "adaptive"])
def test_inference_longer_than_skill_launches_immediately(policy):
    assert launch(policy, False, 1000, 0.5, 6000, 100, 1200, 2) == 0


@pytest.mark.parametrize("cost", [0, 100])
def test_static_panel_never_needs_an_adaptive_check(cost):
    assert recheck("adaptive", 1200, 1200, 2, 400, 0.0, 6000, cost) is False
    assert launch("adaptive", False, 400, 0.0, 6000, cost, 1200, 2) == 0


def test_paid_check_must_improve_endpoint_accuracy_by_half_a_percentage_point():
    # At 0.5 swaps/s and a 100 ms check, 124 and 128 ms ages give gains of
    # 0.459 and 0.535 percentage points, respectively. A 100 ms age gives no gain.
    ages = np.array([0, 100, 124, 128, 1000])
    decisions = recheck("adaptive", ages, 1200, 1, 400, 0.5, 5000, 100)
    np.testing.assert_array_equal(decisions, [False, False, False, True, True])


def test_zero_cost_accepts_even_one_tick_of_gain_at_the_exact_deadline():
    deadline = 1200 + SERVICE
    for age, expected in [(0, False), (TICK, True)]:
        assert recheck("adaptive", age, 1200, 1, 400, 0.5, deadline, 0) is expected
    assert not recheck("adaptive", TICK, 1200, 1, 400, 0.5, deadline - TICK, 0)


def test_deadline_protects_current_and_still_feasible_future_scans():
    def should_check(budget, remaining, latency=400):
        return recheck(
            "adaptive", 400, 1200, remaining, latency, 0.5, 1200 + budget, 100
        )

    assert should_check(SERVICE + 100, 1)
    assert not should_check(SERVICE + 100 - TICK, 1)
    # One more feasible scan needs its service time and an 8 ms latency guard.
    assert should_check(2 * SERVICE + 108, 2)
    assert not should_check(2 * SERVICE + 104, 2)
    assert should_check(2 * SERVICE + 104, 1)
    # A 1000 ms inference hides the full check. No additional time is needed.
    assert should_check(SERVICE + 1000, 2, latency=1000)
