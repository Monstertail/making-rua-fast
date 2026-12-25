"""Paired nonstationary experiments. The environment, not the policy, owns seeds and future events."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .online import CANDIDATES, POLICIES, Agent, World
from .online_physics import run_physics
from .task import MOVE, PASS, N
from .timing import MOTION, bank, write_csv

START = 24000
PILOT = 512
TEST = 2048
DEADLINES = (10000, 11000, 12000, 13000, 14000, 16000, 18000)
COSTS = (120, 0, 300)
DIAGNOSTICS = ("given_latency", "given_rate", "given_both")
POLICY_SET = CANDIDATES + ("known", "online", "overlap")
PHYSICS = ((10000, 120), (11000, 120), (12000, 120), (14000, 120), (12000, 0), (12000, 300))
ALT = Path(__file__).parent / "traces" / "alternate.json"


class Diagnostic(Agent):
    """Ablation only. Retain the online launch rule while replacing selected point estimates."""

    def __init__(self, variant, d, c):
        super().__init__("online", d, c)
        self.variant = variant

    def assisted(self, i, obs, now, world):
        old = self.mean
        if self.variant in ("given_both", "given_latency"):
            self.mean = world.latency(now)
        if self.variant in ("given_both", "given_rate"):
            self.estimate = lambda: world.intensity(now)
        action = self.decide(i, obs, now)
        self.mean = old
        return action


def episode(w, p, d, c, lookup, multipliers, detail=False):
    """One rollout. At each dispatch all earlier releases have completed.
    A check sees the panel at capture and pays c ms before use. Only overlap
    can request a second sensor reading during the preceding move.
    """
    a = Diagnostic(p, d, c) if p in DIAGNOSTICS else Agent(p, d, c)
    end = obs = sample = 0
    checks = correct = hits = timely = 0
    age_sum = effective = 0
    steps = []
    endhits = []
    for i in range(N):
        query = w.panel(i, obs / 1000)
        a.observe(i, obs, w.label(i % 2, obs / 1000))
        delay = 4 * math.ceil(multipliers[i] * w.latency(obs) / 4)
        now = max(end, obs + delay)
        if i:
            if p == "overlap":
                a.observe(i, sample, w.label(i % 2, sample / 1000))
            a.observe(i - 1, end, w.label((i - 1) % 2, end / 1000))
        a.reply(delay)
        if p in DIAGNOSTICS:
            checked, offset, info = a.assisted(i, obs, now, w)
        else:
            known = (w.latency(now), w.intensity(now)) if p == "known" else None
            checked, offset, info = a.decide(i, obs, now, known)
        use_prefetched = bool(checked and p == "overlap" and i)
        at = obs
        slot = "AB".index(lookup[" ".join(query)])
        if checked:
            checks += 1
            if use_prefetched:
                assert obs <= sample and sample + c <= now
                at = sample
            else:
                at = now
                a.observe(i, at, w.label(i % 2, at / 1000))
            slot ^= int(w.panel(i, at / 1000)[1] != query[1])
        submit = now + 4 + (c if checked and not use_prefetched else 0)
        end = submit + int(MOTION[submit // 4])
        sample = submit + round(1000 * MOVE) - c
        ok = slot == w.correct(i, end / 1000)
        correct += ok
        timely += end <= d
        hits += ok and end <= d
        age_sum += submit + 4 - obs
        effective += submit + 4 - at
        endhits.append((end, ok))
        if detail:
            steps.append(
                {
                    "seed": w.seed,
                    "policy": p,
                    "step": i + 1,
                    "obs_ms": obs,
                    "delay_ms": delay,
                    "now_ms": now,
                    "checked": int(checked),
                    "use_ms": at,
                    "end_ms": end,
                    "accurate": int(ok),
                    "hit": int(ok and end <= d),
                    "current_latency_ms": w.latency(now),
                    "request_mean_ms": w.latency(obs),
                    "current_rate": w.intensity(now),
                    "estimated_latency_ms": info.get("latency_ms"),
                    "estimated_rate": info.get("rate"),
                    "lead_ms": info.get("lead_ms"),
                }
            )
        obs = end if offset < 0 else now + offset
    return (hits, timely, checks, end, age_sum / N, effective / N, correct), steps, endhits


def physics(out, workers):
    lut, profiles = bank()
    out.mkdir(exist_ok=True, parents=True)
    jobs = []
    for j, (d, c) in enumerate(PHYSICS):
        for k in range(3):
            seed = START + PILOT + j * 3 + k
            for p in POLICIES:
                jobs.append(
                    {
                        "seed": seed,
                        "policy": p,
                        "deadline_ms": d,
                        "check_ms": c,
                        "lookup": lut,
                        "multipliers": profiles[(seed - START) % 16].tolist(),
                    }
                )
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for job, r in zip(jobs, pool.map(run_physics, jobs)):
            stats, steps, _ = episode(
                World(r["seed"]),
                r["policy"],
                r["deadline_ms"],
                r["check_ms"],
                lut,
                job["multipliers"],
                True,
            )
            r["same_steps"] = int(
                r.pop("steps")
                == [(s["obs_ms"], s["now_ms"], s["end_ms"], bool(s["checked"])) for s in steps]
            )
            for k, v in zip(
                ("hits", "timely", "checks", "elapsed_ms", "age_ms", "fresh_age_ms", "correct"), stats
            ):
                r["event_" + k] = v
            r["same_success"] = int(r["success"] == int(stats[0] >= PASS))
            results.append(r)
            if len(results) % 14 == 0:
                write_csv(out / "physics.csv", results)
                print(
                    "validation",
                    len(results),
                    "/",
                    len(jobs),
                    sum(z["same_steps"] for z in results),
                    flush=True,
                )
    write_csv(out / "physics.csv", results)


def batch(args):
    seeds, profiles, lut, alt = args
    num = len(seeds)
    # score fields: timely hits, timely scans, check count, wall time,
    # observation and latest-evidence ages, total correct across all scans.
    grid = np.empty((len(COSTS), len(DEADLINES), len(POLICY_SET), num, 7), np.float32)
    diag = np.empty((len(DIAGNOSTICS), num, 7), np.float32)
    trace = []
    for j, seed in enumerate(seeds):
        w = World(int(seed))
        prof = profiles[(seed - START) % len(profiles)]

        def rollout(p, d, c, seed=seed, w=w, prof=prof):
            detail = not alt and seed >= START + PILOT and d == 12000 and c == 120 and p == "online"
            res, steps, events = episode(w, p, d, c, lut, prof, detail)
            if detail:
                for s in steps:
                    s["lat_phase"] = sum(s["now_ms"] >= v for v in w.latency_breaks)
                    s["env_phase"] = sum(s["now_ms"] >= v for v in w.rate_breaks)
                trace.extend(steps)
            return res, events

        for u, p in enumerate(POLICY_SET):
            if p in ("online", "known"):
                for i, c in enumerate(COSTS):
                    for k, d in enumerate(DEADLINES):
                        grid[i, k, u, j] = rollout(p, d, c)[0]
            else:
                # These policies never read the deadline. Never rescore an
                # adaptive episode at another deadline.
                for i, c in enumerate(COSTS if p in ("revalidation", "overlap") else COSTS[:1]):
                    result, events = rollout(p, 12000, c)
                    for k, d in enumerate(DEADLINES):
                        grid[i, k, u, j] = [
                            sum(int(ok) for t, ok in events if t <= d),
                            sum(t <= d for t, _ in events),
                            *result[2:],
                        ]
                if p not in ("revalidation", "overlap"):
                    grid[1:, :, u, j] = grid[0, :, u, j]
        for u, p in enumerate(DIAGNOSTICS):
            diag[u, j] = rollout(p, 12000, 120)[0]
    return grid, diag, trace


def simulate(out, workers, alt=False):
    out.mkdir(exist_ok=True, parents=True)
    lookup, bank_delays = bank(ALT) if alt else bank()
    seeds = list(range(START, START + PILOT + TEST))
    jobs = [(seeds[j : j + 32], bank_delays.tolist(), lookup, alt) for j in range(0, len(seeds), 32)]
    grids = []
    ablations = []
    trace = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (g, a, t) in enumerate(pool.map(batch, jobs)):
            grids.append(g)
            ablations.append(a)
            trace.extend(t)
            if (i + 1) % 10 == 0:
                print("scenes", 32 * (i + 1), "of", len(seeds), flush=True)
    np.savez_compressed(
        out / ("alternate.npz" if alt else "primary.npz"),
        scores=np.concatenate(grids, axis=3),
        diagnostics=np.concatenate(ablations, axis=1),
        seeds=seeds,
        policies=POLICY_SET,
        variants=DIAGNOSTICS,
        pilot=PILOT,
        deadlines=DEADLINES,
        costs=COSTS,
        columns=("hits", "timely", "checks", "elapsed_ms", "age_ms", "fresh_age_ms", "correct"),
    )
    if not alt:
        write_csv(out / "estimates.csv", trace)
        (out / "worlds.json").write_text(
            json.dumps({str(seed): World(seed).metadata() for seed in seeds}, indent=2)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--mode", choices=("physics", "grid", "alternate", "all"), default="all")
    args = parser.parse_args()
    if args.mode in ("physics", "all"):
        physics(args.out, args.workers)
    if args.mode in ("grid", "all"):
        simulate(args.out, args.workers)
    if args.mode in ("alternate", "all"):
        simulate(args.out, args.workers, True)
