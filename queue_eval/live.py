"""Wall-clock runs: one persistent local Qwen model, actual FastRUA FIFO, separate MLX process."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from .model import NAME, REV
from .task import (
    HOME,
    MOVE,
    NAMES,
    RATE,
    ROOT,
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
from robot import kernel
from robotd.robots.yam_station.description import description
from robotd.server import Driver, serve


def call(proc, query):
    start = time.monotonic()
    proc.stdin.write(json.dumps(query) + "\n")
    proc.stdin.flush()
    ret = json.loads(proc.stdout.readline())
    ret["wall"] = time.monotonic() - start
    if ret["raw"].strip() not in ("A", "B"):
        raise ValueError(ret)
    return ret


def ready(action):
    if not action.wait(10):
        raise RuntimeError(action.status()) from action.error
    return action.result


def valid_clock(rtf, resyncs):
    return abs(rtf - 1) < 0.03 and resyncs == 0


def run_one(proc, driver, mission, depth, out, init, refresh=False):
    b = driver.backend

    def home(r):
        r.move(pose(HOME), ee="left", duration=1.2 if init else MOVE, line=not init)
        r.step(5)

    ready(kernel.queue(home, views=False))
    trace = Trace()
    with driver.lock:
        origin = driver.c.t
        wall = time.monotonic()
        trace.tick(driver.c)
        b.start_job(mission, origin)
        driver.c.recorder = trace
        resyncs = b.timing["resyncs"]
        late = b.timing["late_ticks"]

    def clock():
        with driver.lock:
            return round(driver.c.t - origin, 6)

    def move(row, rec):
        def skill(r):
            rec["dequeue"] = clock()
            if refresh:
                # The sensor can verify whether the two labels have traded places.
                rec["initial_slot"] = rec["slot"]
                rec["slot"] ^= int(mission.panel(rec["order_idx"], rec["dequeue"])[1] != rec["query"][1])
            goal = pose(xyz(row, rec["slot"]))
            res = r.move(goal, ee="left", duration=MOVE, line=True)
            assert res.reason == "reached", res
            rec["submit"] = round(res.t - res.duration - origin, 6)
            rec["end"] = round(res.t - origin, 6)

        return skill

    actions, rows = [], []
    for i in range(N):
        # One request at a time, reserved slot before sampling. d=0 waits for the previous skill.
        if i > depth:
            ready(actions[i - depth - 1])
        t = clock()
        query = mission.panel(i, t)
        llm = call(proc, query)
        rl = {
            "order_idx": i,
            "obs": t,
            "query": query,
            "llm": llm,
            "slot": "AB".index(llm["raw"].strip()),
            "reply": clock(),
        }
        actions.append(kernel.queue(move(i % 2, rl), name=f"scan-{i}", views=False))
        rows.append(rl)
    for action in actions:
        ready(action)
    elapsed = time.monotonic() - wall
    with driver.lock:
        driver.c.recorder = None
        b.job = None
    ticks = trace.window(origin, rows[-1]["end"])
    stats = score(mission, rows, ticks, depth, "live_refresh" if refresh else "live")
    stats.update(
        wall_s=elapsed,
        rtf=stats["elapsed"] / elapsed,
        resyncs=b.timing["resyncs"] - resyncs,
        late_ticks=b.timing["late_ticks"] - late,
    )
    stats["valid"] = valid_clock(stats["rtf"], stats["resyncs"])
    save(out / f"s{mission.seed}-d{depth}", mission, rows, ticks, stats)
    print(json.dumps(stats), flush=True)
    return stats["valid"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=100)
    p.add_argument("--count", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rate", type=float, default=RATE)
    p.add_argument(
        "--refresh-d3", action="store_true", help="only run d=3 with a digital check at dispatch"
    )
    a = p.parse_args()
    if a.count < 1 or a.rate < 0:
        p.error("count must be positive, rate nonnegative")
    a.out.mkdir(parents=True, exist_ok=False)
    sys.setswitchinterval(0.0005)
    for key in ("ROBOT_KERNEL_EVENTS", "ROBOT_KERNEL_STAGGER", "ROBOT_CAMERA_ADDR", "ROBOT_GPU"):
        os.environ.pop(key, None)
    os.environ["ROBOT_EXIT_STATE"] = "0"
    robot._BEFORE_COMMAND = kernel._before_command
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        addr = f"unix:{tmp}/scan.sock"
        os.environ["ROBOT_ADDR"] = addr
        ready_file = Path(tmp) / "ready"
        with subprocess.Popen(
            [str(ROOT / ".cache/mlx-env/bin/python"), "-u", str(ROOT / "queue_eval/model.py")],
            text=True,
            bufsize=1,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as llm:
            try:
                # Warmup and check the complete domain, without reading future episode state.
                answers = []
                for u in NAMES:
                    for left in range(2):
                        q = [u, NAMES[left], NAMES[1 - left]]
                        ans = call(llm, q)
                        answers.append([q, ans])
                        print("warmup", q, ans, flush=True)
                (a.out / "model.json").write_text(
                    json.dumps({"name": NAME, "revision": REV, "warmup": answers}, indent=2)
                )
                driver = Driver(Station(True), description())
                thread = threading.Thread(
                    target=serve, args=(driver, addr, str(ready_file)), daemon=True
                )
                thread.start()
                while not ready_file.exists():
                    if not thread.is_alive():
                        raise RuntimeError("server unavailable")
                    time.sleep(0.01)
                obs = robot.connect(name="inspection")
                try:
                    for n in range(a.count):
                        # Balanced cyclic period, one copy of each depth per world.
                        depths = [3] if a.refresh_d3 else np.roll([0, 2, 3, 1], n).tolist()
                        for j, d in enumerate(depths):
                            seed = a.start + n
                            for attempt in range(3):
                                valid = run_one(
                                    llm,
                                    driver,
                                    Mission(seed, a.rate),
                                    d,
                                    a.out,
                                    n == 0 and j == 0 and attempt == 0,
                                    a.refresh_d3,
                                )
                                if valid:
                                    break
                                excluded = a.out / "excluded" / f"attempt-{attempt + 1}"
                                excluded.mkdir(parents=True, exist_ok=True)
                                bad = a.out / f"s{seed}-d{d}"
                                bad.rename(excluded / bad.name)
                            else:
                                raise RuntimeError(f"Clock check failed for s{seed}-d{d} three times")
                finally:
                    kernel._drop_action_robot()
                    obs._call("shutdown")
                    obs.close()
                    thread.join(15)
                    if not thread.is_alive():
                        driver.c.listener = None  # Release the driver cycle before native teardown.
            finally:
                llm.stdin.close()


if __name__ == "__main__":
    main()
