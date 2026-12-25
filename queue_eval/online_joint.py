"""New-world follow-up. One inference and one verification per order in every arm.

At the start of each motion, choose how the *next* order will be checked.
The inference launch remains eager. Different information, identical decision rule.
"""

import argparse
import math
from pathlib import Path

import numpy as np

from .online import Agent, World
from .online_eval import ALT, episode
from .online_report import TEST, contrast, draws
from .scheduler import SERVICE, TICK
from .task import MOVE, PASS, N
from .timing import MOTION, bank, write_csv

START = 30000
CONDITIONS = ((12000, 120), (11000, 120), (14000, 120), (14000, 300))
ARMS = ("revalidation", "overlap", "joint_online", "joint_known")


def defer(lat, rate, now, block, cost, left, deadline):
    """Wait for a later panel only if the predicted benefit justifies the time.

    Model the next reply as arriving after lat ms and assume only the
    next check blocks. Protect enough time to finish all remaining orders.
    """
    if not cost:
        return True
    if not rate:
        return False
    arm = SERVICE + cost * int(block)
    excess = max(0, lat - arm + TICK)
    gain = 0.5 * math.exp(-2 * rate * (SERVICE + cost) / 1000) * (-math.expm1(-2 * rate * excess / 1000))
    finish = now + max(arm, lat) + cost + SERVICE + (left - 1) * max(SERVICE, lat)
    return gain > 0.005 and finish <= deadline


def rollout(w, p, deadline, cost, lookup, profile):
    agent = Agent("online", deadline, cost)
    obs = end = sample = hits = blocking = 0
    block = True
    for i in range(N):
        panel = w.panel(i, obs / 1000)
        agent.observe(i, obs, w.label(i % 2, obs / 1000))
        delay = TICK * math.ceil(profile[i] * w.latency(obs) / TICK)
        now = max(end, obs + delay)
        if i:
            if not block:
                assert obs <= sample and sample + cost <= end
                agent.observe(i, sample, w.label(i % 2, sample / 1000))
            agent.observe(i - 1, end, w.label((i - 1) % 2, end / 1000))
        agent.reply(delay)
        next_block = p == "revalidation"
        if i < N - 1 and p.startswith("joint_"):
            lat, rate = (
                (w.latency(now), w.intensity(now))
                if p == "joint_known"
                else (agent.mean, agent.estimate())
            )
            next_block = defer(lat, rate, now, block, cost, N - 1 - i, deadline)
        if block:
            blocking += 1
            sample = now
            agent.observe(i, sample, w.label(i % 2, sample / 1000))
        slot = "AB".index(lookup[" ".join(panel)]) ^ int(w.panel(i, sample / 1000)[1] != panel[1])
        submit = now + TICK + cost * int(block)
        end = submit + int(MOTION[submit // TICK])
        hits += end <= deadline and w.correct(i, end / 1000) == slot
        sample = submit + round(1000 * MOVE) - cost
        obs, block = now, next_block
    return hits, blocking, end


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    idx = draws()
    seeds = np.arange(START, START + TEST)
    worlds = [World(s) for s in seeds]
    raw = np.zeros((2, len(CONDITIONS), len(ARMS), TEST, 3), dtype=np.int32)
    for b, key in enumerate(("primary", "alternate")):
        lut, prof = bank() if b == 0 else bank(ALT)
        for k, (d, c) in enumerate(CONDITIONS):
            for j, w in enumerate(worlds):
                profile = prof[j % len(prof)].tolist()
                for h, p in enumerate(ARMS):
                    data = rollout(w, p, d, c, lut, profile)
                    raw[b, k, h, j] = data
                    if h < 2 and j < 32:
                        stats = episode(w, p, d, c, lut, profile)[0]
                        assert data[0] == stats[0] and data[2] == stats[3]
            scores = raw[b, k]
            ok = (scores[..., 0] >= PASS).astype(np.int8)
            for h, p in enumerate(ARMS):
                for q in [1, 3] if p == "joint_online" else [1]:
                    rows.append(
                        {
                            "bank": key,
                            "deadline_ms": d,
                            "cost_ms": c,
                            "policy": p,
                            "n": TEST,
                            "success": ok[h].mean(),
                            "mean_blocking": scores[h, :, 1].mean(),
                            "mean_ms": scores[h, :, 2].mean(),
                            "baseline": ARMS[q],
                            **contrast(ok[h], ok[q], idx),
                        }
                    )
    write_csv(out / "joint.csv", rows)
    np.savez_compressed(
        out / "joint.npz",
        scores=raw,
        policies=ARMS,
        seeds=seeds,
        conditions=CONDITIONS,
        columns=("hits", "blocking", "elapsed_ms"),
        banks=("primary", "alternate"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
