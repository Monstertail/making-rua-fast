"""Recompute test-set comparisons, estimator diagnostics and wall-clock checks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .online import CANDIDATES, World
from .online_eval import (
    ALT,
    COSTS,
    DEADLINES,
    DIAGNOSTICS,
    PILOT,
    POLICY_SET,
    START,
    TEST,
    episode,
)
from .task import PASS, N
from .timing import bank, write_csv

PRIMARY = (120, 12000)
PAIRED = ("revalidation", "known", "online", "overlap")


def draws():
    # Within each of 16 hardware timing profiles, resample whole worlds,
    # keeping all policy outcomes for each world paired.
    rng = np.random.default_rng(379)
    assert TEST % 16 == 0 and PILOT % 16 == 0
    return (
        rng.integers(0, TEST // 16, size=(5000, TEST), dtype=np.int32) * 16
        + np.arange(TEST, dtype=np.int32) % 16
    )


def contrast(a, b, idx):
    delta = a.astype(np.int8) - b
    ci = np.quantile(delta[idx].mean(axis=1) * 100, [0.025, 0.975])
    return {
        "wins": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
        "ties": int((delta == 0).sum()),
        "delta_pp": 100 * delta.mean(),
        "lo95": ci[0],
        "hi95": ci[1],
    }


def summarize(folder, out):
    assert bank()[0] == bank(ALT)[0]
    idx = draws()
    rows, pairs, cells = [], [], []
    selected = {}
    for src in ("primary", "alternate"):
        with np.load(folder / (src + ".npz")) as f:
            assert tuple(f["policies"]) == POLICY_SET and tuple(f["variants"]) == DIAGNOSTICS
            assert int(f["pilot"]) == PILOT and np.array_equal(
                f["seeds"], START + np.arange(TEST + PILOT)
            )
            assert tuple(f["deadlines"]) == DEADLINES and tuple(f["costs"]) == COSTS
            g, diag, columns = f["scores"], f["diagnostics"], f["columns"]
        for i, c in enumerate(COSTS):
            for j, d in enumerate(DEADLINES):
                tag = {"bank": src, "cost_ms": c, "deadline_ms": d}
                stats = dict(zip(POLICY_SET, g[i, j], strict=True))
                main = (c, d) == PRIMARY
                if main:
                    stats.update(zip(DIAGNOSTICS, diag, strict=True))
                dev = {k: (v[:PILOT, 0] >= PASS).mean() for k, v in stats.items()}
                if src == "primary":
                    selected[c, d] = (
                        max(CANDIDATES, key=dev.get),
                        max((*CANDIDATES, "overlap"), key=dev.get),
                    )
                fixed, expanded = selected[c, d]
                test = {k: v[PILOT:] for k, v in stats.items()}
                ok = {k: (v[:, 0] >= PASS).astype(np.int8) for k, v in test.items()}
                for k, v in test.items():
                    assert len(v) == TEST and np.all(v[:, 0] <= v[:, 1]) and np.all(v[:, 0] <= v[:, 6])
                    rows.append(
                        dict(
                            **tag,
                            policy=k,
                            n=TEST,
                            pilot_rate=dev[k],
                            successes=int(ok[k].sum()),
                            success=ok[k].mean(),
                            **dict(zip(columns, v.mean(axis=0, dtype=float))),
                        )
                    )
                cells.append(
                    dict(
                        **tag,
                        fixed=fixed,
                        expanded=expanded,
                        fixed_rate=ok[fixed].mean(),
                        expanded_rate=ok[expanded].mean(),
                        **{k: ok[k].mean() for k in PAIRED},
                        online_minus_fixed_pp=100 * (ok["online"] - ok[fixed]).mean(),
                        overlap_minus_fixed_pp=100 * (ok["overlap"] - ok[fixed]).mean(),
                        overlap_minus_revalidation_pp=100 * (ok["overlap"] - ok["revalidation"]).mean(),
                    )
                )
                if main:
                    comparisons = [
                        ("online", fixed),
                        ("online", "known"),
                        ("online", expanded),
                        ("known", fixed),
                        ("overlap", "revalidation"),
                        ("overlap", "known"),
                        *((variant, "online") for variant in DIAGNOSTICS),
                        ("known", "given_both"),
                    ]
                    for a, b in dict.fromkeys(comparisons):
                        pairs.append(dict(**tag, a=a, b=b, **contrast(ok[a], ok[b], idx)))
    write_csv(out / "summary.csv", rows)
    write_csv(out / "cells.csv", cells)
    write_csv(out / "contrasts.csv", pairs)
    return cells


def tracking(folder, out):
    with (folder / "estimates.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == TEST * N

    def col(name):
        return np.array([float(r[name] or "nan") for r in rows]).reshape(TEST, N)

    results = []
    for par, phase in [("latency_ms", "lat_phase"), ("rate", "env_phase")]:
        est, truth, regime = col("estimated_" + par), col("current_" + par), col(phase)
        # Count decisions since the first dequeue after each change. If
        # another change intervenes, start a new group and truncate the old one.
        age = np.zeros_like(regime)
        for j in range(1, N):
            age[:, j] = np.where(regime[:, j] != regime[:, j - 1], 0, age[:, j - 1] + 1)
        groups = [("all", np.ones_like(est, dtype=bool)), ("initial", regime == 0)]
        groups += [("post_" + str(k + 1), (age == k) & (regime > 0)) for k in range(3)]
        groups.append(("post_4plus", (age >= 3) & (regime > 0)))
        if par == "rate":
            groups.extend([("high", truth >= 0.42), ("low", truth <= 0.06)])
        for name, mask in groups:
            use = mask & np.isfinite(est)
            errors = est[use] - truth[use]
            results.append(
                {
                    "parameter": par,
                    "group": name,
                    "n": int(use.sum()),
                    "missing": int(mask.sum() - use.sum()),
                    "mean_estimate": est[use].mean(),
                    "mean_truth": truth[use].mean(),
                    "bias": errors.mean(),
                    "mae": np.abs(errors).mean(),
                    "median_ae": np.median(np.abs(errors)),
                    "zero_share": (est[use] == 0).mean(),
                }
            )
    write_csv(out / "tracking.csv", results)


def matched(live, out):
    """Audit the difference between the live clock and idealized service on those same worlds."""
    lookup, profiles = bank()
    checks, actions, waits = [], [], []
    for path in live:
        for file in sorted(path.glob("s*/episode.json")):
            data = json.loads(file.read_text())
            s = data["stats"]
            p, seed = s["policy"], s["seed"]
            if p not in PAIRED:
                continue
            w = World(seed)
            cost, deadline = PRIMARY
            assert w.metadata() == s["world"]
            ref, steps, _ = episode(w, p, deadline, cost, lookup, [1.0] * N, detail=True)
            bank_hits = [
                episode(w, p, deadline, cost, lookup, profile)[0][0] for profile in profiles.tolist()
            ]
            checks.append(
                {
                    "seed": seed,
                    "policy": p,
                    "live_hits": s["deadline_hits"],
                    "nominal_hits": ref[0],
                    "live_pass": s["deadline_success"],
                    "nominal_pass": int(ref[0] >= PASS),
                    "same_pass": int(s["deadline_success"] == int(ref[0] >= PASS)),
                    "mean_bank_success": np.mean(np.array(bank_hits) >= PASS),
                    "live_ms": s["elapsed_ms"],
                    "nominal_ms": ref[3],
                }
            )
            for r, t in zip(data["decisions"], steps, strict=True):
                if p == "overlap" and r["step"] > 1:
                    waits.append(max(0, r["ready_ms"] - round(1000 * r["dequeue"])))
                live_use = r.get("sample_ms", round(1000 * (r["dequeue"] if r["checked"] else r["obs"])))
                actions.append(
                    {
                        "seed": seed,
                        "policy": p,
                        "step": r["step"],
                        "live_sample_ms": live_use,
                        "nominal_sample_ms": t["use_ms"],
                        "live_end_ms": round(1000 * r["end"]),
                        "nominal_end_ms": t["end_ms"],
                        "live_hit": int(r["deadline_hit"]),
                        "nominal_hit": t["hit"],
                        "switches_in_window_ms": "|".join(
                            f"{1000 * x:.4f}"
                            for x in w.flips[r["row"]]
                            if min(live_use, t["use_ms"])
                            <= x * 1000
                            <= max(t["end_ms"], round(1000 * r["end"]))
                        ),
                    }
                )
    write_csv(out / "matched.csv", checks)
    write_csv(out / "matched_steps.csv", actions)
    return {
        "same_pass_vs_nominal": sum(r["same_pass"] for r in checks),
        "paired_trials": len(checks),
        "prefetch_count": len(waits),
        "waited_at_dequeue": sum(v > 0 for v in waits),
        "max_extra_ms": max(waits),
    }


def validate_physics(folder):
    with (folder / "physics.csv").open() as f:
        physics = list(csv.DictReader(f))
    assert len(physics) == 126
    for r in physics:
        assert int(r["same_steps"]) == int(r["same_success"]) == 1
        assert all(
            r[k] == r["event_" + k] for k in ("hits", "timely", "correct", "elapsed_ms", "checks")
        )
    return physics


def validate(folder, live, out):
    physics = validate_physics(folder)
    rows, runs, timing = [], {}, []
    for path in live:
        for file in sorted(path.glob("s*/episode.json")):
            data = json.loads(file.read_text())
            s = data["stats"]
            p, seed = s["policy"], s["seed"]
            assert s["valid"] and abs(s["rtf"] - 1) < 0.03 and not s["resyncs"]
            assert (s["check_ms"], s["deadline_ms"]) == PRIMARY
            assert (seed, p) not in runs and len(data["decisions"]) == N
            assert s["deadline_hits"] == sum(x["deadline_hit"] for x in data["decisions"])
            for i, r in enumerate(data["decisions"]):
                assert r["obs"] <= r["reply"] <= r["dequeue"] <= r["submit"] <= r["end"]
                if p == "overlap":
                    assert r["ready_ms"] == r["sample_ms"] + s["check_ms"]
                    assert r["sample_ms"] >= round(1000 * r["obs"])
                    assert r["ready_ms"] <= round(1000 * r["submit"])
                    if i:
                        assert r["sample_ms"] >= data["decisions"][i - 1]["next_sample_due_ms"]
                timing.append(r["llm"]["wall"] * 1000)
            runs[seed, p] = s
            rows.append({k: v for k, v in s.items() if k != "world"})
    seeds = sorted({seed for seed, p in runs if p in PAIRED})
    assert all(runs[seed, p]["world"] == runs[seed, "online"]["world"] for seed in seeds for p in PAIRED)
    write_csv(out / "live.csv", rows)
    paired = []
    for p in PAIRED:
        data = [runs[seed, p] for seed in seeds]
        paired.append(
            dict(
                policy=p,
                n=len(data),
                passes=sum(s["deadline_success"] for s in data),
                **{
                    k: np.mean([s[k] for s in data])
                    for k in (
                        "deadline_hits",
                        "deadline_timely",
                        "checks",
                        "elapsed_ms",
                        "mean_mlx_ms",
                        "mean_injected_ms",
                        "mean_latency_ms",
                    )
                },
            )
        )
    write_csv(out / "live_paired.csv", paired)
    audit = {
        **matched(live, out),
        "physics": len(physics),
        "physics_max_mm": max(float(r["max_error_mm"]) for r in physics),
        "live": len(rows),
        "paired_seeds": seeds,
        "live_calls": len(timing),
        "mlx_median_ms": np.median(timing),
        "mlx_p95_ms": np.quantile(timing, 0.95),
        "live_rtf_min": min(r["rtf"] for r in rows),
        "live_rtf_max": max(r["rtf"] for r in rows),
        "live_max_mm": max(r["max_error_mm"] for r in rows),
        "resyncs": sum(r["resyncs"] for r in rows),
        "misread": sum(r["misread"] for r in rows),
        "excluded": sum(len(list(path.glob("excluded/*/*/episode.json"))) for path in live),
    }
    (out / "checks.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--live", type=Path, nargs="+")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.live:
        validate(args.grid, args.live, args.out)
    elif (args.grid / "physics.csv").is_file():
        validate_physics(args.grid)
    cells = summarize(args.grid, args.out)
    tracking(args.grid, args.out)
    from .online_plots import plots

    plots(cells, args.out)
