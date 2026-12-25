"""Causal queue-depth-one scheduling in 4 ms controller ticks.

The API accepts scalars for the FastRUA worker and broadcasts over NumPy arrays
for the timing sweep. Decisions use only the past, the run configuration, and a
latency prior. In particular there is no seed, next delay, or label trajectory.
"""

import numpy as np

POLICIES = ("serial", "eager", "jit", "revalidation", "adaptive")
TICK = 4
SERVICE = 848  # dispatch 4 ms + 840 ms commanded motion + 4 ms controller tick


def _int(x):
    return int(x) if np.ndim(x) == 0 else np.asarray(x, dtype=np.int32)


def _bool(x):
    return bool(x) if np.ndim(x) == 0 else np.asarray(x, dtype=bool)


def launch(policy, checked, latency_ms, rate, deadline_ms, check_ms, deq_ms, remaining):
    """Time from this dequeue to the next observation. -1 waits until skill end."""
    if policy == "serial":
        return -1
    if policy in ("eager", "revalidation"):
        return 0
    if policy not in ("jit", "adaptive"):
        raise ValueError(policy)
    service = SERVICE + checked * check_ms
    # Multipliers rounded from the original 192-request calibration set.
    lead = 1.18 * latency_ms  # approximate p95
    if policy == "adaptive":
        spare = deadline_ms - deq_ms - service - (remaining - 1) * np.maximum(SERVICE, latency_ms)
        # Reserve more of the latency tail under deadline pressure. If there
        # is ample slack, take a newer observation and tolerate a short wait.
        lead = latency_ms * np.where(
            spare <= 0.15 * latency_ms, 1.28, np.where(spare > latency_ms, 1.0, 1.18)
        )
        lead = np.where(rate == 0, service, lead)
    return _int(np.maximum(0, service - TICK * np.ceil(lead / TICK)))


def recheck(policy, age_ms, now_ms, remaining, latency_ms, rate, deadline_ms, check_ms):
    """Whether to sample the panel again now. The result costs check_ms to process."""
    if policy == "revalidation":
        return True
    if policy in ("serial", "eager", "jit"):
        return False
    if policy != "adaptive":
        raise ValueError(policy)
    # P(even flips over t) = (1+exp(-2*rate*t))/2. The sensor samples
    # at dequeue, before paying its processing cost. Never query the future.
    gain = 0.5 * (
        np.exp(-2 * rate * (SERVICE + check_ms) / 1000) - np.exp(-2 * rate * (SERVICE + age_ms) / 1000)
    )
    # Protect as many still-feasible scans as possible, including this one.
    # A long next inference can hide part or all of the recheck time.
    period = np.maximum(SERVICE, latency_ms)
    slack = deadline_ms - now_ms - SERVICE
    future = np.clip(slack // period, 0, remaining - 1)
    tax = np.where(future > 0, np.maximum(0, SERVICE + check_ms - period), check_ms)
    guard = (0.02 + 0.10 * np.clip((latency_ms - 420) / 420, 0, 1)) * latency_ms * np.sqrt(future)
    room = slack - future * period
    fits = (slack >= check_ms) & ((tax == 0) | (room >= tax + guard))
    # Avoid paid checks worth less than half a percentage point per order.
    return _bool((gain > np.where(check_ms == 0, 0.0, 0.005)) & fits)
