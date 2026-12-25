"""Validate online decisions with real MuJoCo execution and replayed model requests."""

import math

from .online import Agent, World
from .task import DT, HOME, MOVE, PASS, N, Station, Trace, pose, score, xyz

# Configure MuJoCo in task.py before importing the robot driver.
# isort: split
import robot
from robotd.core.controller import Controller
from robotd.robots.yam_station.description import description

TICK_MS = round(DT * 1000)


def run_physics(job):
    """Replay a changing world. Only the known policy gets the current regime."""
    policy, seed = job["policy"], job["seed"]
    deadline, cost = job["deadline_ms"], job["check_ms"]
    multipliers, lookup = job["multipliers"], job["lookup"]
    if len(multipliers) != N or any(not math.isfinite(x) or x < 0 for x in multipliers):
        raise ValueError(f"Expected {N} finite nonnegative delay multipliers")
    if cost < 0:
        raise ValueError("Negative check duration")
    overlap = policy == "overlap"
    move_ms = round(MOVE * 1000)
    if overlap and (cost % TICK_MS or cost >= move_ms):
        raise ValueError("Overlapped check must fit within motion on the controller clock")
    world = World(seed)
    agent = Agent(policy, deadline, cost)
    backend = Station(False)
    try:
        c = Controller(backend, description())
        home = c.submit(robot.Move(pose(HOME), ee="left", duration=1.2))
        while not home.chain_finished():
            c.tick()
        if home.last().result["reason"] != "reached":
            raise RuntimeError(home.last().result)
        for _ in range(50):
            c.tick()
        origin = c.t
        trace = Trace()
        trace.tick(c)
        backend.start_job(world, origin)
        c.recorder = trace
        rows = []
        now = 0

        def sense(i):
            agent.observe(i, now, world.label(i % 2, now / 1000))

        def observe(i):
            sense(i)
            query = world.panel(i, now / 1000)
            slot = "AB".index(lookup[" ".join(query)])
            delay = TICK_MS * math.ceil(multipliers[i] * world.latency(now) / TICK_MS)
            rows.append(
                {
                    "obs_ms": now,
                    "obs": now / 1000,
                    "query": query,
                    "initial_slot": slot,
                    "slot": slot,
                    "reply_ms": now + delay,
                    "reply": (now + delay) / 1000,
                }
            )
            if delay == 0:
                agent.reply(0)

        def tick():
            nonlocal now
            c.tick()
            now += TICK_MS
            # A queued request may finish before the preceding motion. Give
            # the scheduler the delay only once the simulated reply arrives.
            if rows and rows[-1]["reply_ms"] == now:
                agent.reply(now - rows[-1]["obs_ms"])

        next_obs = 0
        pending_panel = None
        for i in range(N):
            if len(rows) == i:
                while now < next_obs:
                    tick()
                observe(i)
            row = rows[i]
            while now < row["reply_ms"]:
                tick()
            known = (world.latency(now), world.intensity(now)) if policy == "known" else None
            check, offset, _ = agent.decide(i, row["obs_ms"], now, known)
            row.update(dequeue_ms=now, checked=bool(check))
            synchronous = check and not (overlap and i > 0)
            if overlap and (not check or offset != 0):
                raise ValueError("Overlap requires eager launch and per-order verification")
            if synchronous:
                sense(i)
                panel = world.panel(i, now / 1000)
            elif overlap:
                if pending_panel is None or pending_panel[0] > now:
                    raise RuntimeError("Missing or unfinished overlapped panel")
                _, panel = pending_panel
                pending_panel = None
            if check:
                # Only swap the original decision if the label mapping changed.
                row["slot"] ^= int(panel[1] != row["query"][1])
            next_obs = now + int(offset) if offset >= 0 else -1
            dispatch = now + TICK_MS + (cost if synchronous else 0)
            move = None
            sample_at = None
            while move is None or not move.chain_finished():
                if i + 1 < N and len(rows) == i + 1 and 0 <= next_obs <= now:
                    observe(i + 1)
                if move is None and now >= dispatch:
                    row["submit"] = now / 1000
                    target = pose(xyz(i % 2, row["slot"]))
                    move = c.submit(robot.Move(target, ee="left", duration=MOVE, line=True))
                    if overlap and i + 1 < N:
                        sample_at = now + move_ms - cost
                tick()
                # Test immediately after advancing, including the completion
                # tick itself when processing the sensor costs zero.
                if sample_at == now:
                    sense(i + 1)
                    pending_panel = (now + cost, world.panel(i + 1, now / 1000))
            result = move.last().result
            if result["reason"] != "reached" or round((result["t"] - origin) * 1000) != now:
                raise RuntimeError(result)
            row.update(end=now / 1000, end_ms=now)
            sense(i)
        c.recorder = None
        ticks = trace.window(origin, now / 1000)
    finally:
        backend.close()

    # Reuse measured TCP and joint-reference scoring, then apply this job's deadline.
    stats = score(world, rows, ticks, int(policy != "serial"), "online_physics")
    hits = sum(r["accurate"] and r["end_ms"] <= deadline for r in rows)
    return {
        "policy": policy,
        "seed": seed,
        "deadline_ms": deadline,
        "check_ms": cost,
        "hits": int(hits),
        "timely": int(sum(r["end_ms"] <= deadline for r in rows)),
        "correct": stats["correct"],
        "success": int(hits >= PASS),
        "elapsed_ms": now,
        "age_ms": sum(round(r["age"] * 1000) for r in rows) / N,
        "scan_age_ms": sum(r["end_ms"] - r["obs_ms"] for r in rows) / N,
        "dequeue_age_ms": sum(r["dequeue_ms"] - r["obs_ms"] for r in rows) / N,
        "checks": sum(r["checked"] for r in rows),
        "max_error_mm": stats["max_error_mm"],
        "steps": [(r["obs_ms"], r["dequeue_ms"], r["end_ms"], r["checked"]) for r in rows],
    }
