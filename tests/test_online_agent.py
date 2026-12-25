"""Causal scheduling and one real MuJoCo controller trial without MLX or saved traces."""

import math

import pytest

from queue_eval.online import CANDIDATES, POLICIES, Agent, World
from queue_eval.online_physics import run_physics
from queue_eval.scheduler import SERVICE, TICK
from queue_eval.task import NAMES, PASS, TOL, N

ALL = tuple(dict.fromkeys((*POLICIES, *CANDIDATES)))


def test_world_changes_on_physical_clock_and_is_reproducible():
    world = World(613)
    other = World(613)
    assert world.metadata() == other.metadata()
    assert world.flips == other.flips
    assert world.want == other.want
    for read, breaks, values in [
        (world.latency, world.latency_breaks, world.latencies),
        (world.intensity, world.rate_breaks, world.rates),
    ]:
        assert len(breaks) >= 1
        assert read(0) == values[0]
        for i, t in enumerate(breaks):
            assert read(t - 1) == values[i] != read(t) == values[i + 1]


@pytest.mark.parametrize("policy", ALL)
def test_only_known_policy_consumes_privileged_parameters(policy):
    a = Agent(policy, 12000, 120)
    a.observe(0, 0, 0)
    a.reply(320)
    params = (864, 0.35)
    with pytest.raises(ValueError):
        a.decide(0, 0, 320, None if policy == "known" else params)
    check, offset, info = a.decide(0, 0, 320, params if policy == "known" else None)
    assert isinstance(check, bool)
    assert isinstance(offset, int)
    if policy == "serial":
        assert not check and offset == -1
    elif policy in ("eager", "revalidation", "overlap"):
        assert offset == 0 and check == (policy != "eager")
    elif policy.startswith("jit"):
        assert not check and 0 <= offset < SERVICE
    else:
        assert 0 <= offset <= SERVICE + 120
        assert info["latency_ms"] == (params[0] if policy == "known" else 320)
        assert info["rate"] == (params[1] if policy == "known" else None)


def test_online_cold_start_has_no_inherited_history_and_waits_for_reply():
    old = Agent("online", 12000, 120)
    old.observe(0, 0, 0)
    old.reply(480)
    old.observe(0, 480, 1)
    assert old.estimate() > 0

    a = Agent("online", 12000, 120)
    assert a.estimate() is None
    a.observe(0, 0, 0)
    with pytest.raises(ValueError):
        a.decide(0, 0, 0)
    a.reply(880)
    _, _, info = a.decide(0, 0, 880)
    assert info["latency_ms"] == 880
    assert info["rate"] is None
    assert old.estimate() > 0


def test_repeated_read_has_zero_exposure_and_rows_are_distinct():
    a = Agent("online", 12000, 120)
    a.observe(0, 0, 0)
    a.observe(0, 0, 0)
    a.observe(1, 100, 1)
    assert a.estimate() is None
    with pytest.raises(ValueError):
        a.observe(0, 99, 1)
    a.observe(2, 100, 0)  # Same row as order 0.
    assert a.estimate() == 0
    a.observe(3, 200, 0)
    assert a.estimate() > 0


def test_latency_tracks_slowdown_and_recovers():
    a = Agent("online", 30000, 120)
    estimates = []
    now = 0
    for i, delay in enumerate((200, 200, 960, 960, 200, 200)):
        a.observe(i, now, 0)
        a.reply(delay)
        _, _, info = a.decide(i, now, now + delay)
        estimates.append(info["latency_ms"])
        now += delay + SERVICE
    assert estimates[1] < estimates[2] <= estimates[3] <= 960
    assert 200 <= estimates[5] <= estimates[4] < estimates[3]


def test_rate_tracks_changes_and_quiet_periods_without_infinities():
    a = Agent("online", 20000, 120)
    a.observe(0, 0, 1)
    a.observe(0, 500, 1)
    assert a.estimate() == 0
    for j in range(2, 8):
        a.observe(0, j * 500, j % 2)
        assert math.isfinite(a.estimate()) and a.estimate() > 0
    active = a.estimate()
    for j in range(8, 28):
        a.observe(0, j * 500, 1)
    assert 0 <= a.estimate() < active


def test_unobserved_swaps_do_not_reveal_hidden_dynamics():
    # Same observation stream, distinct underlying trajectories and future regimes.
    worlds = [World(713), World(713)]
    worlds[0].flips[0] = []
    worlds[1].flips[0] = [0.12, 0.16, 2.3]
    worlds[1].latencies[-1] *= 2
    worlds[1].rates[-1] *= 2
    decisions = []
    for w in worlds:
        a = Agent("online", 12000, 120)
        a.observe(0, 0, w.label(0, 0))
        a.reply(200)
        a.observe(0, 200, w.label(0, 0.2))
        decisions.append(a.decide(0, 0, 200))
    assert decisions[0] == decisions[1]
    assert decisions[0][2]["rate"] == 0


def test_online_mujoco_only_uses_latency_at_query_and_no_true_rate(monkeypatch):
    lookup = {
        f"{want} {left} {right}": "A" if want == left else "B"
        for want in NAMES
        for left, right in (NAMES, NAMES[::-1])
    }
    seed = 6090
    deadline = 12000
    profile = [1.0, 0.85, 1.15] * (N // 3)
    true_latency = World.latency
    request_times = []

    def record_latency(w, ms):
        request_times.append(ms)
        return true_latency(w, ms)

    def reject_rate(*args):
        pytest.fail("Online trial read the privileged change rate")

    monkeypatch.setattr(World, "latency", record_latency)
    monkeypatch.setattr(World, "intensity", reject_rate)
    result = run_physics(
        {
            "policy": "online",
            "seed": seed,
            "lookup": lookup,
            "multipliers": profile,
            "deadline_ms": deadline,
            "check_ms": 120,
        }
    )
    assert result["max_error_mm"] <= TOL * 1000
    steps = result["steps"]
    assert len(steps) == N
    assert request_times == [obs for obs, *_ in steps]
    w = World(seed)
    previous_dequeue = previous_end = hits = 0
    for i, (obs, dequeue, end, check) in enumerate(steps):
        assert previous_dequeue <= obs <= dequeue < end
        delay = TICK * math.ceil(profile[i] * true_latency(w, obs) / TICK)
        assert dequeue == max(previous_end, obs + delay)
        source = dequeue if check else obs
        hits += end <= deadline and w.correct(i, source / 1000) == w.correct(i, end / 1000)
        previous_dequeue, previous_end = dequeue, end
    assert result["hits"] == hits
    assert result["success"] == int(hits >= PASS)
    assert result["elapsed_ms"] == steps[-1][2]


def test_joint_has_no_hidden_regime_queries(monkeypatch):
    from queue_eval.online_joint import rollout
    from queue_eval.timing import bank

    def forbidden(*args):
        pytest.fail("Online policy read true swap intensity")

    monkeypatch.setattr(World, "intensity", forbidden)
    lut, profiles = bank()
    hits, blocking, elapsed = rollout(World(30000), "joint_online", 12000, 120, lut, profiles[0])
    assert 0 <= hits <= N and 1 <= blocking <= N
    assert elapsed > (SERVICE - TICK) * N


@pytest.mark.parametrize("policy", ["overlap", "revalidation"])
@pytest.mark.parametrize("cost", [0, 120, 300])
def test_joint_control_matches_event_reference(policy, cost):
    from queue_eval.online_eval import episode
    from queue_eval.online_joint import rollout
    from queue_eval.timing import bank

    w = World(30001)
    lut, profiles = bank()
    hits, blocking, end = rollout(w, policy, 12000, cost, lut, profiles[1])
    ref, steps, _ = episode(w, policy, 12000, cost, lut, profiles[1], detail=True)
    assert (hits, end) == (ref[0], ref[3])
    assert blocking == (1 if policy == "overlap" else N)
    if policy == "overlap":
        for s in steps[1:]:
            assert s["obs_ms"] <= s["use_ms"] and s["use_ms"] + cost <= s["now_ms"]


def test_joint_checks_defer_only_if_slack_and_staleness_warrant_it():
    from queue_eval.online_joint import defer

    assert defer(1080, 0.4, 5000, False, 120, 5, 14000)
    assert not defer(1080, 0.4, 5000, False, 120, 5, 10000)
    assert not defer(1080, 0, 5000, False, 120, 5, 14000)
    assert not defer(400, 0.4, 5000, False, 120, 5, 14000)


def test_shifted_lookup_does_not_silently_fix_model_errors():
    from queue_eval.online_eval import episode
    from queue_eval.timing import bank

    lut, profiles = bank()
    wrong = {k: "B" if v == "A" else "A" for k, v in lut.items()}
    w = World(607)
    w.flips = [[0.58, 1.66], [0.52, 2.2]]
    for p in ("revalidation", "overlap", "online"):
        right = episode(w, p, 12000, 120, lut, profiles[2])[0]
        inverted = episode(w, p, 12000, 120, wrong, profiles[2])[0]
        assert right[0] + inverted[0] == right[1] == inverted[1]
        assert right[6] + inverted[6] == N
