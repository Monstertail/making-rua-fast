"""Run changing worlds with the native FastRUA queue, real-time MuJoCo and local MLX."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .live import call, ready, valid_clock
from .model import NAME, REV
from .online import POLICIES, Agent, World
from .task import (
    HOME,
    MOVE,
    NAMES,
    PASS,
    ROOT,
    N,
    Station,
    Trace,
    pose,
    save,
    score,
    xyz,
)

# Import the driver after task.py has configured MuJoCo for this platform.
# isort: split
import robot
from robot import kernel
from robotd.robots.yam_station.description import description
from robotd.server import Driver, serve


class SamplingTrace(Trace):
    """Capture the next order's sensor panel on a real control tick.

    Scheduling and retrieval both hold the driver lock, just like tick().
    No future panel is calculated when a request is armed.
    """

    def __init__(self, mission, origin):
        super().__init__()
        self.mission = mission
        self.origin = origin
        self.due = {}
        self.samples_by_order = {}

    def capture(self, c):
        if self.due:
            now = round((c.t - self.origin) * 1000)
            for i, due in list(self.due.items()):
                if now >= due:
                    self.samples_by_order[i] = now, self.mission.panel(i, now / 1000)
                    del self.due[i]

    def tick(self, c):
        super().tick(c)
        self.capture(c)


def run_one(proc, driver, mission, policy, args, init):
    """Queue at most one future scan. The control clock drives all scheduling decisions."""
    backend = driver.backend
    deadline = args.deadline_ms
    cost = args.check_ms
    agent = Agent(policy, deadline, cost)
    overlap = policy == "overlap"
    sensor_lock = threading.Lock()
    # The main thread can capture a request or reply while the RPC thread
    # returns the preceding motion's earlier completion timestamp. Merge them
    # at the two barriers where the agent can use the information.
    pending = []

    def observe(i, ms):
        pending.append((ms, i, int(mission.label(i % 2, ms / 1000))))

    def flush(cutoff, replies_only=False):
        if replies_only:
            # The fixed overlapping policy never uses a panel to decide when
            # to run. Keep labels in sample order until the check is ready.
            for event in pending.copy():
                ms, index, value = event
                if ms <= cutoff and index is None:
                    agent.reply(value)
                    pending.remove(event)
            return
        pending.sort(key=lambda event: event[0])
        while pending and pending[0][0] <= cutoff:
            ms, index, value = pending.pop(0)
            if index is None:
                agent.reply(value)
            else:
                agent.observe(index, ms, value)

    def home(r):
        r.move(pose(HOME), ee="left", duration=1.2 if init else MOVE, line=not init)
        r.step(5)

    ready(kernel.queue(home, views=False))
    with driver.lock:
        origin = driver.c.t
        trace = SamplingTrace(mission, origin) if overlap else Trace()
        wall = time.monotonic()
        trace.tick(driver.c)
        backend.start_job(mission, origin)
        driver.c.recorder = trace
        resyncs = backend.timing["resyncs"]
        late = backend.timing["late_ticks"]

    def clock_ms():
        with driver.lock:
            return round(1000 * (driver.c.t - origin))

    def wait_until(ms):
        target = origin + ms / 1000
        if not driver.advance_until(lambda: driver.c.t >= target - 1e-8, timeout=10):
            raise TimeoutError(f"Simulator stalled waiting for {ms} ms")

    def move(i, row, dequeued):
        def skill(r):
            with sensor_lock:
                now = clock_ms()
                obs_ms = round(row["obs"] * 1000)
                flush(now, replies_only=overlap and i > 0)
                known = (mission.latency(now), mission.intensity(now)) if policy == "known" else None
                check, offset, info = agent.decide(i, obs_ms, now, known)
                row.update(
                    dequeue=now / 1000,
                    dequeue_age_ms=now - obs_ms,
                    checked=bool(check),
                    next_offset_ms=int(offset),
                    estimates=info,
                )
                if overlap and i + 1 < N:
                    # Include the first check on the critical path, then
                    # schedule one asynchronous sample per next order.
                    due = now + (cost if i == 0 else 0) + 4 + round(1000 * MOVE) - cost
                    with driver.lock:
                        trace.due[i + 1] = max(now, due)
                        trace.capture(driver.c)
                    row["next_sample_due_ms"] = max(now, due)
                if check and not overlap:
                    # Relabel at dequeue, preserving any mistake in the initial answer.
                    panel = mission.panel(i, now / 1000)
                    row["check_query"] = panel
                    row["slot"] ^= int(panel[1] != row["query"][1])
                    observe(i, now)
                    flush(now)
            # A new observation can overlap both verification and motion.
            dequeued.set()
            if overlap:
                if i == 0:
                    sample_ms = now
                    panel = mission.panel(i, now / 1000)
                else:
                    wait_until(rows[i - 1]["next_sample_due_ms"])
                    with driver.lock:
                        sample_ms, panel = trace.samples_by_order.pop(i)
                ready_ms = sample_ms + cost
                wait_until(ready_ms)
                row.update(sample_ms=sample_ms, ready_ms=ready_ms, check_query=panel)
                row["slot"] ^= int(panel[1] != row["query"][1])
                with sensor_lock:
                    pending.append((sample_ms, i, NAMES.index(panel[1])))
                    flush(max(now, ready_ms))
            elif check and cost:
                wait_until(now + cost)
            result = r.move(pose(xyz(i % 2, row["slot"])), ee="left", duration=MOVE, line=True)
            if result.reason != "reached":
                raise RuntimeError(result)
            row["submit"] = round(1000 * (result.t - result.duration - origin)) / 1000
            end = round(1000 * (result.t - origin))
            row["end"] = end / 1000
            with sensor_lock:
                observe(i, end)
                flush(end, replies_only=overlap and i + 1 < N)

        return skill

    rows, actions = [], []
    try:
        for i in range(N):
            with sensor_lock:
                obs_ms = clock_ms()
                obs = obs_ms / 1000
                query = mission.panel(i, obs)
                observe(i, obs_ms)
            # The environment controls the added delay. The agent receives
            # the total measured duration, never the target or raw MLX time.
            target_ms = round(mission.latency(obs_ms))
            llm = call(proc, query)
            raw_ms = clock_ms() - obs_ms
            if raw_ms < target_ms:
                wait_until(obs_ms + target_ms)
            with sensor_lock:
                reply_ms = clock_ms()
                pending.append((reply_ms, None, reply_ms - obs_ms))
            reply = reply_ms / 1000
            slot = "AB".index(llm["raw"].strip())
            row = {
                "order_idx": i,
                "obs": obs,
                "query": query,
                "llm": llm,
                "target_ms": target_ms,
                "injected_ms": reply_ms - obs_ms - raw_ms,
                "latency_ms": reply_ms - obs_ms,
                "initial_slot": slot,
                "slot": slot,
                "reply": reply,
            }
            rows.append(row)
            dequeued = threading.Event()
            action = kernel.queue(move(i, row, dequeued), name=f"scan-{i}", views=False)
            actions.append(action)
            if i == N - 1:
                break
            if not dequeued.wait(10):
                ready(action)  # Propagate any kernel error before reporting a timeout.
                raise TimeoutError(f"Scan {i} did not start")
            now = round(row["dequeue"] * 1000)
            offset = row["next_offset_ms"]
            if offset == -1:
                ready(action)
            elif offset > 0:
                wait_until(now + offset)
            elif offset < 0:
                raise ValueError(f"Unexpected launch offset {offset}")
        for action in actions:
            ready(action)
        elapsed = time.monotonic() - wall
    finally:
        with driver.lock:
            driver.c.recorder = None
            backend.job = None
            resyncs = backend.timing["resyncs"] - resyncs
            late = backend.timing["late_ticks"] - late

    ticks = trace.window(origin, rows[-1]["end"])
    stats = score(mission, rows, ticks, int(policy != "serial"), "online_live")
    for row in rows:
        row["deadline_within"] = round(row["end"] * 1000) <= deadline
        row["deadline_hit"] = row["deadline_within"] and row["accurate"]
    hits = sum(r["deadline_hit"] for r in rows)
    stats.update(
        policy=policy,
        world=mission.metadata(),
        check_ms=cost,
        deadline_ms=deadline,
        deadline_hits=hits,
        deadline_success=int(hits >= PASS),
        deadline_timely=sum(r["deadline_within"] for r in rows),
        checks=sum(r["checked"] for r in rows),
        changes=sum(r["initial_slot"] != r["slot"] for r in rows),
        elapsed_ms=round(1000 * stats["elapsed"]),
        age_ms=1000 * stats["age"],
        scan_age_ms=1000 * stats["scan_age"],
        dequeue_age_ms=sum(r["dequeue_age_ms"] for r in rows) / N,
        mean_latency_ms=sum(r["latency_ms"] for r in rows) / N,
        mean_mlx_ms=1000 * sum(r["llm"]["wall"] for r in rows) / N,
        mean_injected_ms=sum(r["injected_ms"] for r in rows) / N,
        wall_s=elapsed,
        rtf=stats["elapsed"] / elapsed,
        resyncs=resyncs,
        late_ticks=late,
    )
    stats["valid"] = valid_clock(stats["rtf"], resyncs)
    save(args.out / f"s{mission.seed}-{policy}", mission, rows, ticks, stats)
    print(json.dumps(stats), flush=True)
    return stats["valid"]


def run_block(args, proc, driver):
    for n in range(args.count):
        seed = args.start + n
        rotation = n % len(args.policies)
        for j, policy in enumerate(args.policies[rotation:] + args.policies[:rotation]):
            for attempt in range(3):
                if run_one(proc, driver, World(seed), policy, args, n == j == attempt == 0):
                    break
                excluded = args.out / "excluded" / f"attempt-{attempt + 1}"
                excluded.mkdir(parents=True, exist_ok=True)
                bad = args.out / f"s{seed}-{policy}"
                bad.rename(excluded / bad.name)
            else:
                raise RuntimeError(f"Clock check failed three times for seed {seed}, {policy}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--start", type=int, default=6000)
    parser.add_argument("--deadline-ms", type=int, default=12000)
    parser.add_argument("--check-ms", type=int, default=120)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    args = parser.parse_args()
    if args.start < 0 or args.count < 1:
        parser.error("Use a positive count and nonnegative seed")
    if args.deadline_ms <= 0 or args.check_ms < 0:
        parser.error("Use a positive deadline and nonnegative check cost")
    if "overlap" in args.policies and args.check_ms >= round(1000 * MOVE):
        parser.error("Overlapped verification must fit within one motion")
    if len(set(args.policies)) != len(args.policies):
        parser.error("Duplicate policy name")
    args.out.mkdir(parents=True, exist_ok=False)
    sys.setswitchinterval(0.0005)
    for key in ("ROBOT_KERNEL_EVENTS", "ROBOT_KERNEL_STAGGER", "ROBOT_CAMERA_ADDR", "ROBOT_GPU"):
        os.environ.pop(key, None)
    os.environ["ROBOT_EXIT_STATE"] = "0"
    robot._BEFORE_COMMAND = kernel._before_command
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        addr = f"unix:{tmp}/scan.sock"
        ready_file = Path(tmp) / "ready"
        os.environ["ROBOT_ADDR"] = addr
        with subprocess.Popen(
            [str(ROOT / ".cache/mlx-env/bin/python"), "-u", str(ROOT / "queue_eval/model.py")],
            text=True,
            bufsize=1,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as proc:
            try:
                warmup = []
                for want in NAMES:
                    for a in range(2):
                        query = [want, NAMES[a], NAMES[1 - a]]
                        warmup.append([query, call(proc, query)])
                (args.out / "model.json").write_text(
                    json.dumps({"name": NAME, "revision": REV, "warmup": warmup}, indent=2)
                )
                driver = Driver(Station(True), description())
                thread = threading.Thread(
                    target=serve, args=(driver, addr, str(ready_file)), daemon=True
                )
                thread.start()
                while not ready_file.exists():
                    if not thread.is_alive():
                        raise RuntimeError("Simulator unavailable")
                    time.sleep(0.01)
                observer = robot.connect(name="inspection")
                try:
                    run_block(args, proc, driver)
                finally:
                    kernel._drop_action_robot()
                    observer._call("shutdown")
                    observer.close()
                    thread.join(15)
                    if not thread.is_alive():
                        driver.c.listener = None  # Release the driver cycle before native teardown.
            finally:
                proc.stdin.close()


if __name__ == "__main__":
    main()
