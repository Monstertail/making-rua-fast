"""Deterministic inspection tests using synthetic control ticks, without inference or rendering."""

import numpy as np
import pytest

from queue_eval import live
from queue_eval.task import DT, HORIZON, PASS, TOL, VMIN, Mission, N, score, xyz


def mission():
    m = Mission(42, rate=0)
    m.want = [0] * N
    m.initial = [0, 1]
    return m


def scans(n, offset=0.0):
    """One scan per second. The reference stays fixed one tick after submission, then changes."""
    rows, ticks = [], [[0.0] * 13]
    for i in range(n):
        start = offset + i
        slot = i % 2
        rows.append(
            {
                "obs": start,
                "reply": start + 0.2,
                "submit": start + 0.25,
                "end": start + 1.0,
                "slot": slot,
            }
        )
        for dt, ref in ((0.25 + DT, i), (0.25 + 2 * DT, i + 1), (1.0, i + 1)):
            ticks.append([start + dt, *xyz(i % 2, slot), 0.0, 0.0, 0.0, ref, 0.0, 0.0, 0.0, 0.0, 0.0])
    return rows, np.array(ticks)


def test_paired_missions_and_static_control():
    a, b = Mission(13), Mission(13)
    static = Mission(13, rate=0)
    assert a.initial == b.initial == static.initial
    assert a.want == b.want == static.want
    assert a.flips == b.flips and all(a.flips)
    assert static.flips == [[], []]


def test_label_changes_at_exact_swap_time_and_recovers_after_two():
    m = mission()
    m.flips[0] = [0.5, 1.0]
    assert m.panel(0, 0.5 - 1e-8) == ("red", "red", "blue")
    assert m.panel(0, 0.5) == ("red", "blue", "red")
    assert m.panel(0, 1.0) == ("red", "red", "blue")
    m.want[2] = 1
    assert m.correct(2, 0.5) == 0 and m.correct(2, 1.0) == 1
    assert m.correct(1, 0.4) == m.correct(1, 0.5) == m.correct(1, 1.0) == 1


def test_staleness_at_endpoint_is_distinct_from_misreading():
    m = mission()
    m.flips = [[1.0], [1.25, 2.0]]  # Row 0 swaps at the scan, row 1 swaps twice before its scan.
    rows, ticks = scans(3)
    stats = score(m, rows, ticks, 0, "test")
    assert [r["stale"] for r in rows] == [True, False, False]
    assert [r["read_ok"] for r in rows] == [True, True, False]
    assert [r["hit"] for r in rows] == [False, True, False]
    assert stats["misread"] == stats["stale"] == stats["hits"] == 1


def test_rebinding_preserves_original_read_and_scores_executed_slot():
    m = mission()
    m.flips[0] = [0.21]
    rows, ticks = scans(1)
    rows[0].update(initial_slot=0, slot=1)
    ticks[-1, 1:4] = xyz(0, 1)
    stats = score(m, rows, ticks, 0, "test")
    assert stats["stale"] == stats["hits"] == 1 and stats["misread"] == 0


@pytest.mark.parametrize("delay,success", [(0.0, 1), (DT, 0)])
def test_exact_deadline_and_pass_threshold(delay, success):
    rows, ticks = scans(N, offset=HORIZON - PASS + delay)
    stats = score(mission(), rows, ticks, 0, "test")
    assert stats["correct"] == N
    assert stats["timely"] == stats["hits"] == PASS - 1 + success
    assert stats["success"] == success
    assert rows[PASS - 1]["within"] == bool(success)


def test_first_changed_reference_age_and_measured_tcp_error():
    rows, ticks = scans(2)
    rows[1]["obs"] = 0.5
    ticks[-1, 1] += TOL + 0.001
    stats = score(mission(), rows, ticks, 1, "test")
    assert rows[1]["ref"] == pytest.approx(1.25 + 2 * DT)
    assert rows[1]["age"] == pytest.approx(0.75 + 2 * DT)
    assert stats["age"] == pytest.approx(0.5 + 2 * DT)
    assert stats["scan_age"] == pytest.approx(1.25)
    assert stats["max_error_mm"] == pytest.approx(1000 * TOL + 1)
    assert stats["hits"] == 1 and not rows[1]["accurate"]
    ticks[:, 7:] = 0
    with pytest.raises(ValueError, match="No changed reference"):
        score(mission(), rows, ticks, 1, "test")


def test_utilization_is_time_weighted_and_strictly_above_threshold():
    rows, ticks = scans(1)
    ticks[1:, 4] = [VMIN, VMIN + 0.001, 0.021]
    stats = score(mission(), rows, ticks, 0, "test")
    assert stats["util"] == pytest.approx(1 - ticks[1, 0])
    assert stats["util_5"] == pytest.approx(1.0)
    assert stats["util_20"] == pytest.approx(1 - ticks[2, 0])


def test_window_utilization_excludes_post_deadline_motion():
    rows, ticks = scans(2, offset=HORIZON - 1.0)
    ticks[ticks[:, 0] > HORIZON, 4] = VMIN * 2
    stats = score(mission(), rows, ticks, 0, "test")
    assert stats["util_window"] == 0.0
    assert stats["util"] == pytest.approx(1.0 / (HORIZON + 1.0))


@pytest.mark.parametrize(
    "replies,expected",
    [
        ([0.2, 1.2, 2.2, 3.2], 0),  # No earlier job remains even though own submit is later.
        ([0.2, 1.0 - 5e-8, 2.0, 3.0], 0),  # Ends within clock tolerance count as finished.
        ([0.2, 1.0 - 2e-7, 2.0, 3.0], 1),  # First job already submitted but still executing.
        ([0.2, 0.5, 0.7, 0.9], 3),  # One executing plus two queued before the fourth reply.
    ],
)
def test_peak_waiting_counts_only_unfinished_previous_orders(replies, expected):
    rows, ticks = scans(4)
    for i, row in enumerate(rows):
        row.update(obs=0.0 if not i else replies[i - 1], reply=replies[i])
    stats = score(mission(), rows, ticks, 3, "test")
    assert stats["peak_waiting"] == expected


@pytest.mark.parametrize(
    "rtf,resyncs,valid",
    [
        (1.0, 0, True),
        (0.971, 0, True),
        (1.029, 0, True),
        (0.97, 0, False),
        (1.03, 0, False),
        (1.0, 1, False),
    ],
)
def test_valid_clock(rtf, resyncs, valid):
    assert live.valid_clock(rtf, resyncs) == valid


def test_simulated_fifo_and_recheck_share_the_same_clocks(tmp_path):
    """A frozen response table plus fixed delays lets this exercise the real controller without MLX."""
    from queue_eval.analyze import load_record
    from queue_eval.replay import simulate

    lut = {"blue red blue": "B", "blue blue red": "A", "red red blue": "A", "red blue red": "B"}
    delays = {"seed": 101, "depth": 1, "delays": [0.24] * N}
    trials = {}
    for kind in ("replay", "refresh"):
        simulate((tmp_path, 7, 3, kind, lut, delays))
        stats, rows = load_record(tmp_path / kind / "s7-d3" / "episode.json")
        assert stats["peak_waiting"] == 3
        assert stats["misread"] == 0
        assert [r["obs"] for r in rows[:4]] == pytest.approx([0.0, 0.24, 0.48, 0.72])
        assert [r["obs"] for r in rows[4:]] == [r["end"] for r in rows[:-4]]
        trials[kind] = rows
    before, after = trials.values()
    assert any(r["changed_at_dispatch"] for r in after)
    for a, b in zip(before, after):
        assert (a["obs"], a["reply"], a["dequeue"], a["end"]) == (
            b["obs"],
            b["reply"],
            b["dequeue"],
            b["end"],
        )
        assert a["slot"] == b["initial_slot"]
        assert (a["slot"] != b["slot"]) == b["changed_at_dispatch"]
