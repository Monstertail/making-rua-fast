"""Paired accelerated MuJoCo trials using observed prompt responses and latency traces.

No model or RPC calls during replay. Advance the same Controller by one control tick,
maintain a single inference in flight, and permit FIFO service concurrently.
"""

import argparse
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .model import NAME, REV
from .task import (
    DT,
    HOME,
    MOVE,
    RATE,
    Mission,
    N,
    Station,
    Trace,
    pose,
    save,
    score,
    xyz,
)

# The task sets the macOS MuJoCo backend before robotd imports the scene.
# isort: split
import robot
from robotd.core.controller import Controller
from robotd.robots.yam_station.description import description


def read_bank(folder):
    meta = json.loads((folder / "model.json").read_text())
    if (meta["name"], meta["revision"]) != (NAME, REV):
        raise ValueError("Unexpected model")
    lut = {}
    traces = []
    for file in sorted(folder.glob("s*-d*/episode.json")):
        data = json.loads(file.read_text())
        st = data["stats"]
        if not st["valid"] or st["mode"] != "live" or len(data["decisions"]) != N:
            raise ValueError(file)
        delays = []
        for row in data["decisions"]:
            q = " ".join(row["query"])
            reply = row["llm"]["raw"].strip()
            if lut.setdefault(q, reply) != reply:
                raise ValueError("This replay requires deterministic answers per query.")
            delays.append(row["llm"]["wall"])
        traces.append({"seed": st["seed"], "depth": st["depth"], "delays": delays})
    if len(lut) != 4 or not traces:
        raise ValueError("Need observations of all four possible queries.")
    return {"name": NAME, "revision": REV, "lookup": lut, "traces": traces}


def simulate(args):
    out, seed, depth, kind, lut, profile = args
    mission = Mission(seed, 0 if kind == "static" else RATE)
    b = Station(False)
    try:
        c = Controller(b, description())
        homing = c.submit(robot.Move(pose(HOME), ee="left", duration=1.2))
        while not homing.chain_finished():
            c.tick()
        for _ in range(50):
            c.tick()
        trace = Trace()
        origin = c.t
        trace.tick(c)
        b.start_job(mission, origin)
        c.recorder = trace
        rows = []
        fifo = deque()
        pending = None
        running = None
        dispatch = None
        completed = 0
        while completed < N:
            t = round(c.t - origin, 6)
            if t > 100:
                raise TimeoutError(args[:4])
            if running is not None and running.chain_finished():
                result = running.last().result
                if result["reason"] != "reached":
                    raise RuntimeError(result)
                rows[completed]["end"] = round(result["t"] - origin, 6)
                running = None
                completed += 1
                if completed == N:
                    break
            if pending is not None and t >= pending - 1e-8:
                rows[-1]["reply"] = t
                fifo.append(len(rows) - 1)
                pending = None
            # One nominal control tick for dispatch, independent of depth.
            if running is None and fifo and dispatch is None:
                idx = fifo.popleft()
                rec = rows[idx]
                rec["dequeue"] = t
                if kind == "refresh":
                    # Ideal digital recheck. Preserve any initial model error. No future information.
                    rec["initial_slot"] = rec["slot"]
                    rec["slot"] ^= int(mission.panel(idx, t)[1] != rec["query"][1])
                dispatch = t + DT
            if dispatch is not None and t >= dispatch - 1e-8:
                if idx != completed:
                    raise AssertionError("FIFO order")
                rec["submit"] = t
                running = c.submit(
                    robot.Move(pose(xyz(idx % 2, rec["slot"])), ee="left", duration=MOVE, line=True)
                )
                dispatch = None
            i = len(rows)
            if i < N and pending is None and i - completed <= depth:
                query = mission.panel(i, t)
                answer = lut[" ".join(query)]
                delay = profile["delays"][i]
                rows.append(
                    {
                        "obs": t,
                        "query": query,
                        "llm": {"raw": answer, "wall": delay, "cached": True},
                        "slot": "AB".index(answer),
                    }
                )
                pending = t + delay
            c.tick()
        c.recorder = None
        ticks = trace.window(origin, rows[-1]["end"])
    finally:
        b.close()
    stats = score(mission, rows, ticks, depth, kind)
    stats.update(trace_seed=profile["seed"], trace_depth=profile["depth"])
    save(out / kind / f"s{seed}-d{depth}", mission, rows, ticks, stats)
    return stats


def main():
    p = argparse.ArgumentParser()
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--source", type=Path, help="complete live block to extract cue answers and delays"
    )
    inputs.add_argument("--bank", type=Path, help="use previously extracted bank.json")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=96)
    p.add_argument("--static", type=int, default=16)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    bank = read_bank(a.source) if a.source else json.loads(a.bank.read_text())
    profiles = bank["traces"]
    if set(range(a.count)) & {r["seed"] for r in profiles}:
        p.error("Choose non-overlapping live and replay seeds.")
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "bank.json").write_text(json.dumps(bank, indent=2))
    jobs = [(a.out, r["seed"], r["depth"], "check", bank["lookup"], r) for r in profiles]
    for seed in range(a.count):
        # Same delays per order across depths, counterfactual refresh and static label controls.
        profile = profiles[seed % len(profiles)]
        for kind, depths in [
            ("replay", range(4)),
            ("static", range(4) if seed < a.static else []),
            ("refresh", [3]),
        ]:
            jobs.extend((a.out, seed, d, kind, bank["lookup"], profile) for d in depths)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i, stats in enumerate(pool.map(simulate, jobs)):
            if i < 4 or (i + 1) % 20 == 0 or i == len(jobs) - 1:
                print(i + 1, len(jobs), stats, flush=True)


if __name__ == "__main__":
    main()
