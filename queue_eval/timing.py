"""Measured model timings and controller tick arithmetic shared by replay experiments."""

import csv
import json
from pathlib import Path

import numpy as np

from .scheduler import TICK
from .task import N

BANK = Path(__file__).parent / "traces" / "primary.json"


def bank(path=BANK):
    data = json.loads(path.read_text())
    profiles = np.array([v["delays"] for v in data["traces"]])
    assert profiles.shape == (16, N)
    return data["lookup"], profiles / profiles.mean()


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def motion_ticks():
    """Mirror 2 ms MuJoCo time accumulation and 4 ms controller completion.

    From the common lockstep reset (homing + 50 ticks) the simulation clock
    starts at 1.396 s. A 0.84 s command finishes on tick 210 or 211 depending
    on whether elapsed floating-point time has reached 0.84. The event model
    assumes successful settling, checked independently in online_physics.py.
    """
    clock = np.r_[0.0, np.cumsum(np.full(51000, 0.002))][698::2]
    return 840 + TICK * ((clock[210:] - clock[:-210]) < 0.84).astype(np.int32)


MOTION = motion_ticks()
