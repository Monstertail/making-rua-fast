"""Two-station inspection. The bin panel is a timestamped digital sensor, independent of camera rendering."""

import json
import os
import sys
from bisect import bisect_right
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("I2RT_ROOT", str(ROOT / ".cache/i2rt"))
if sys.platform == "darwin":
    os.environ["MUJOCO_GL"] = "cgl"
import numpy as np

import robot
from robotd.backends.mujoco_sim import MujocoYamBackend
from robotd.robots.yam_station import scene as S

N, HORIZON, PASS = 12, 12.0, 10
MOVE, DT, VMIN, TOL = 0.84, 0.004, 0.01, 0.008
RATE = 1 / 6
NAMES = ("red", "blue")
RGBA = ((0.93, 0.12, 0.08, 1), (0.1, 0.34, 0.94, 1))
HOME = (0.42, 0.26, 0.1)


def xyz(row, slot):
    return (0.30 + 0.12 * row, 0.20 + 0.12 * slot, 0.10)


def pose(point):
    return robot.pose(point, rpy=[np.pi, 0, np.pi])


def make_scene():
    return S.SceneConfig(
        objects=[
            S.Obj(
                f"pad_{row}_{slot}",
                fixed=True,
                pos=(*xyz(row, slot)[:2], 0.005),
                rgba=RGBA[slot],
                size=(0.032, 0.032, 0.005),
            )
            for row in range(2)
            for slot in range(2)
        ]
    )


class Mission:
    def __init__(self, seed, rate=RATE):
        self.seed, self.rate = seed, rate
        r = np.random.default_rng(seed)
        self.want = r.integers(0, 2, N).tolist()
        self.initial = r.integers(0, 2, 2).tolist()
        self.flips = [[] for _ in range(2)]
        for row in range(2):
            t = 0.0
            while rate > 0 and t < 300:
                t += float(r.exponential(1 / rate))
                self.flips[row].append(t)

    def label(self, row, t):
        return self.initial[row] ^ (bisect_right(self.flips[row], t) % 2)

    def panel(self, i, t):
        a = self.label(i % 2, t)
        return (NAMES[self.want[i]], NAMES[a], NAMES[1 - a])

    def correct(self, i, t):
        return self.label(i % 2, t) ^ self.want[i]


class Station(MujocoYamBackend):
    def __init__(self, realtime):
        super().__init__(make_scene(), realtime=realtime)
        self.ids = [[self.model.geom(f"pad_{r}_{s}_geom").id for s in range(2)] for r in range(2)]
        self.job = None

    def start_job(self, job, origin):
        self.origin = origin
        self.job = job
        self.last = [None, None]
        self.display()

    def display(self):
        if self.job:
            t = self.data.time - self.origin
            for row in (0, 1):
                state = self.job.label(row, t)
                if self.last[row] != state:
                    for j in (0, 1):
                        self.model.geom_rgba[self.ids[row][j]] = RGBA[j ^ state]
                    self.last[row] = state

    def advance(self, dt):
        super().advance(dt)
        self.display()


class Trace:
    """Tap measured TCP, velocity and commanded arm joints on every real FastRUA control tick."""

    def __init__(self):
        self.samples = []

    def tick(self, c):
        self.samples.append((c.t, *c.T["left"][:3, 3], *c.v["left"], *c.q_ref[:6]))

    def window(self, origin, end):
        samples = np.asarray(self.samples)
        samples[:, 0] -= origin
        return samples[(samples[:, 0] >= -1e-6) & (samples[:, 0] <= end + 1e-6)]


def score(mission, rows, ticks, depth, mode):
    t = ticks[:, 0]
    speed = np.linalg.norm(ticks[:, 4:7], axis=1)
    ref_change = np.r_[False, np.linalg.norm(np.diff(ticks[:, 7:], axis=0), axis=1) > 1e-9]
    for i, r in enumerate(rows):
        changed = np.flatnonzero(ref_change & (t > r["submit"] + 1e-6) & (t < r["end"]))
        if not len(changed):
            raise ValueError(f"No changed reference: {r}")
        k = changed[0]
        ref = t[k]
        q = np.searchsorted(t, r["end"] - 1e-6)
        delta = np.linalg.norm(ticks[q, 1:4] - xyz(i % 2, r["slot"]))
        if abs(t[q] - r["end"]) > 1.0e-6:
            raise RuntimeError("Missing endpoint tick")
        at_obs = mission.correct(i, r["obs"])
        at_end = mission.correct(i, r["end"])
        matching = r["slot"] == at_end
        timely = r["end"] <= HORIZON + 1e-6
        r.update(
            step=i + 1,
            row=i % 2,
            ref=float(ref),
            age=float(ref - r["obs"]),
            scan_age=r["end"] - r["obs"],
            error_mm=1000 * float(delta),
            read_ok=(r.get("initial_slot", r["slot"]) == at_obs),
            stale=at_obs != at_end,
            required_slot=at_end,
            within=timely,
            accurate=bool(matching and delta <= TOL),
            hit=bool(timely and matching and delta <= TOL),
        )
    end = rows[-1]["end"]
    elapsed = np.diff(t)
    active = elapsed * (speed[1:] > VMIN)
    window_dt = np.diff(np.minimum(t, HORIZON))
    util_window = float((window_dt * (speed[1:] > VMIN)).sum() / min(end, HORIZON))
    hits = sum(r["hit"] for r in rows)
    return dict(
        seed=mission.seed,
        rate=mission.rate,
        mode=mode,
        depth=depth,
        util=float(active.sum() / end),
        util_window=util_window,
        age=float(np.mean([r["age"] for r in rows])),
        scan_age=float(np.mean([r["scan_age"] for r in rows])),
        elapsed=end,
        hits=hits,
        success=int(hits >= PASS),
        timely=sum(r["within"] for r in rows),
        correct=sum(r["accurate"] for r in rows),
        stale=sum(r["stale"] for r in rows),
        misread=sum(not r["read_ok"] for r in rows),
        max_error_mm=max(r["error_mm"] for r in rows),
        peak_waiting=max(
            sum(prev["end"] > r["reply"] + 1e-7 for prev in rows[:i]) for i, r in enumerate(rows)
        ),
        **{f"util_{v}": float((elapsed * (speed[1:] > v / 1000)).sum() / end) for v in (5, 20)},
    )


def save(out, mission, rows, ticks, stats):
    out.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(out / "ticks.npz", tick=ticks)
    (out / "episode.json").write_text(
        json.dumps(
            {
                "stats": stats,
                "orders": mission.want,
                "initial": mission.initial,
                "flips": [[f for f in times if f <= stats["elapsed"]] for times in mission.flips],
                "decisions": rows,
            },
            indent=2,
        )
    )
