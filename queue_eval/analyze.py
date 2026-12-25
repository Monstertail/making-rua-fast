"""Re-score controller traces, export per-trial data and estimate paired treatment effects."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .task import DT, HORIZON, PASS, RATE, Mission, N, score

METRICS = (
    "util",
    "age",
    "success",
    "hits",
    "correct",
    "timely",
    "stale",
    "misread",
    "elapsed",
    "scan_age",
    "max_error_mm",
    "peak_waiting",
    "util_window",
    "util_5",
    "util_20",
    "no_deadline",
    "stale_at_dispatch",
    "miss_at_motion",
    "mean_latency",
    "late_hits",
)


def csv_dump(path, rows):
    keys = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(keys), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load_record(file):
    data = json.loads(file.read_text())
    s = data["stats"]
    rows = data["decisions"]
    exp = Mission(s["seed"], s["rate"])
    if s["rate"] != (0 if s["mode"] == "static" else RATE):
        raise ValueError(f"Unexpected rate in {file}")
    with np.load(file.with_name("ticks.npz")) as tickfile:
        ticks = tickfile["tick"]
    assert len(rows) == N and np.allclose(np.diff(ticks[:, 0]), DT, rtol=0, atol=1e-6)
    assert abs(ticks[0, 0]) < 1e-6
    assert exp.want == data["orders"] and exp.initial == data["initial"]
    assert s.get("valid", True), file
    recalc = score(exp, rows, ticks, s["depth"], s["mode"])
    assert all(
        np.isclose(recalc[k], s[k]) for k in ["hits", "age", "elapsed", "util", "success", "correct"]
    )
    s.update(recalc)
    assert s["peak_waiting"] <= s["depth"]
    d = s["depth"]
    for i, r in enumerate(rows):
        assert tuple(r["query"]) == exp.panel(i, r["obs"])
        assert r["obs"] <= r["reply"] <= r["dequeue"] <= r["submit"] < r["ref"] <= r["end"]
        assert not i or r["obs"] >= rows[i - 1]["reply"] and r["dequeue"] >= rows[i - 1]["end"]
        assert i <= d or r["obs"] >= rows[i - d - 1]["end"]
        a = "AB".index(r["llm"]["raw"].strip())
        assert a == r.get("initial_slot", r["slot"])
        changed = exp.correct(i, r["obs"]) != exp.correct(i, r["dequeue"])
        assert r["slot"] == (a ^ (changed and s["mode"].endswith("refresh")))
        r["changed_at_dispatch"] = changed
        r["changed_during_motion"] = exp.correct(i, r["dequeue"]) != exp.correct(i, r["end"])
        r["wall_error"] = abs((r["reply"] - r["obs"]) - r["llm"]["wall"])
    s.update(
        no_deadline=int(s["correct"] >= PASS),
        late_hits=s["correct"] - s["hits"],
        stale_at_dispatch=sum(r["changed_at_dispatch"] for r in rows),
        miss_at_motion=sum(r["changed_during_motion"] for r in rows),
        mean_latency=np.mean([r["llm"]["wall"] for r in rows]),
    )
    return s, rows


def values(group, k):
    return np.array([g[k] for g in group], dtype=float)


def bootstrap(x):
    # Sample entire missions. For contrasts x already contains the paired differences.
    rng = np.random.default_rng(20261218)
    idx = rng.integers(0, len(x), size=(10000, len(x)))
    return tuple(np.quantile(x[idx].mean(axis=1), [0.025, 0.975]))


def wilson(x):
    z = 1.95996398454
    n = len(x)
    p = x.mean()
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0, (p + z * z / (2 * n) - half) / (1 + z * z / n)), min(
        1, (p + z * z / (2 * n) + half) / (1 + z * z / n)
    )


def contrast(name, g1, g2):
    a = {s["seed"]: s for s in g1}
    b = {s["seed"]: s for s in g2}
    assert set(a) == set(b), name
    out = []
    for key in (
        "success",
        "util",
        "age",
        "hits",
        "elapsed",
        "correct",
        "stale_at_dispatch",
        "no_deadline",
    ):
        delta = np.array([a[seed][key] - b[seed][key] for seed in sorted(a)])
        lo, hi = bootstrap(delta)
        row = {
            "contrast": name,
            "metric": key,
            "n": len(delta),
            "difference": delta.mean(),
            "lo": lo,
            "hi": hi,
        }
        if key == "success":
            wins = int(sum(delta > 0))
            losses = int(sum(delta < 0))
            m = wins + losses
            p = min(1.0, 2 * sum(math.comb(m, i) for i in range(min(wins, losses) + 1)) / (2**m))
            row.update(wins=wins, losses=losses, exact_p_two_sided=p)
        out.append(row)
    return out


def analyze(live, replay, out):
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(
        [f for folder in live for f in folder.glob("s*-d*/episode.json")]
        + list(replay.glob("*/s*-d*/episode.json"))
    )
    episodes = {}
    groups = defaultdict(list)
    actions = []
    for f in files:
        s, rows = load_record(f)
        key = s["mode"], s["depth"], s["seed"]
        if key in episodes:
            raise ValueError(key)
        episodes[key] = (s, rows)
        groups[key[:2]].append(s)
        for r in rows:
            entry = {"mode": key[0], "depth": key[1], "seed": key[2], "step": r["step"]}
            entry.update({k: v for k, v in r.items() if k not in ("llm", "query", "order_idx")})
            entry.update(want=r["query"][0], A=r["query"][1], B=r["query"][2], **r["llm"])
            actions.append(entry)
    if not episodes:
        raise ValueError("No live or replay episodes found")
    summary = []
    sensitivity = []
    for (kind, d), g in sorted(groups.items()):
        s = {"mode": kind, "depth": d, "n": len(g), "passes": sum(r["success"] for r in g)}
        for k in METRICS:
            x = values(g, k)
            s[k] = x.mean()
            if k in ("util", "age", "hits", "success"):
                s[k + "_lo"], s[k + "_hi"] = (wilson if k == "success" else bootstrap)(x)
        summary.append(s)
        for horizon in [11, HORIZON, 13, 14, math.inf]:
            hits = [
                sum(
                    r["accurate"] and r["end"] <= horizon + 1e-6 for r in episodes[kind, d, j["seed"]][1]
                )
                for j in g
            ]
            for threshold in [9, PASS, 11]:
                sensitivity.append(
                    {
                        "mode": kind,
                        "depth": d,
                        "n": len(g),
                        "seconds": horizon,
                        "threshold": threshold,
                        "success": np.mean(np.array(hits) >= threshold),
                        "hits": np.mean(hits),
                    }
                )
    contrasts = []
    for mode in ("live", "replay", "static"):
        for da, db in [(1, 0), (2, 1), (3, 1), (3, 0), (3, 2)]:
            if groups[mode, da] and groups[mode, db]:
                contrasts.extend(contrast(f"{mode}_d{da}-d{db}", groups[mode, da], groups[mode, db]))
    for mode, ref in [("live_refresh", "live"), ("refresh", "replay")]:
        if groups[mode, 3]:
            contrasts.extend(contrast(mode + "-d3", groups[mode, 3], groups[ref, 3]))
    checks = []
    for (kind, d, seed), (s, rows) in episodes.items():
        if kind != "check" or ("live", d, seed) not in episodes:
            continue
        actual, orig = episodes["live", d, seed]
        checks.append(
            dict(
                seed=seed,
                depth=d,
                same_success=int(actual["success"] == s["success"]),
                slot_differences=sum(a["slot"] != b["slot"] for a, b in zip(orig, rows)),
                **{k + "_mae": abs(s[k] - actual[k]) for k in ("age", "util", "hits", "elapsed")},
            )
        )
    for name, items in [
        ("episodes", [s for s, _ in episodes.values()]),
        ("actions", actions),
        ("summary", summary),
        ("sensitivity", sensitivity),
        ("contrasts", contrasts),
        ("validation", checks),
    ]:
        if items:
            csv_dump(out / (name + ".csv"), items)
    print("Mode             d   n   util    age    success   hits  accurate  stale pre-dispatch")
    for s in summary:
        print(
            f"{s['mode']:16} {s['depth']} {s['n']:3}   {s['util']:.1%}   {s['age']:.3f}   {s['success']:6.1%}"
            f" {s['hits']:6.2f}    {s['correct']:6.2f}    {s['stale_at_dispatch']:5.2f}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", type=Path, nargs="+", default=[])
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    analyze(a.live, a.replay, a.out)
