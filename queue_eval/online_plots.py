"""Figures for the primary replay and the separate, equal-budget timing experiment."""

import csv

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

INK, MUTED, RULE = "#152c45", "#4a6177", "#dae3ec"
GRAY, BLUE, ORANGE, TEAL = "#596d82", "#3256bc", "#ae510e", "#00786c"


def _figure(title, subtitle):
    fig = Figure(figsize=(11, 5.6), facecolor="white")
    fig.text(0.045, 0.905, title, size=18, weight="bold", color=INK)
    fig.text(0.045, 0.843, subtitle, size=11, color=MUTED)
    return fig


def _rule(fig, y, start=0.045, stop=0.955):
    fig.add_artist(Line2D([start, stop], [y, y], transform=fig.transFigure, color=RULE, lw=0.9))


def _comparison(cells):
    data = [r for r in cells if r["bank"] == "primary" and int(r["cost_ms"]) == 120]
    data.sort(key=lambda r: int(r["deadline_ms"]))
    deadlines = [int(r["deadline_ms"]) / 1000 for r in data]
    fig = _figure(
        "The benefit of overlapping verification depends on the deadline",
        "Paired event replay   /   2,048 test scenarios   /   120 ms per check   /   10 of 12 targets required",
    )
    ax = fig.add_axes([0.096, 0.245, 0.493, 0.505])
    ax.set(xlim=(9.8, 18.2), ylim=(0, 75), xticks=deadlines, yticks=range(0, 76, 15))
    ax.set_xlabel("Deadline (s)", labelpad=7, color=INK)
    ax.set_ylabel("Episode success (%)", labelpad=8, color=INK)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=MUTED)
    ax.grid(axis="y", color=RULE)
    ax.axvspan(11.82, 12.18, color="#e8eef8", lw=0)
    labels = [
        ("overlap", "Fixed overlap", TEAL, "D", "-"),
        ("known", "Known parameters", ORANGE, "^", "-"),
        ("fixed_rate", "Best original fixed", GRAY, "s", "--"),
        ("online", "Online estimates", BLUE, "o", "-."),
    ]
    fig.text(0.635, 0.732, "Policy", weight="bold", color=INK)
    fig.text(0.955, 0.732, "At 12 s", ha="right", weight="bold", color=INK)
    _rule(fig, 0.703, 0.635)
    for i, (key, label, color, marker, style) in enumerate(labels):
        values = [100 * float(r[key]) for r in data]
        kwargs = {
            "color": color,
            "marker": marker,
            "ls": style,
            "lw": 2,
            "ms": 6.5,
            "mec": "white",
            "mew": 0.65,
        }
        ax.plot(deadlines, values, **kwargs)
        y = 0.64 - 0.104 * i
        fig.add_artist(
            Line2D([0.635, 0.656, 0.677], [y] * 3, transform=fig.transFigure, markevery=[1], **kwargs)
        )
        fig.text(0.689, y, label, va="center", size=10.5, color=INK)
        fig.text(
            0.955,
            y,
            f"{values[deadlines.index(12)]:.2f}%",
            ha="right",
            va="center",
            color=color,
            size=12,
            weight="bold",
        )
    _rule(fig, 0.257, 0.635)
    _rule(fig, 0.121)
    fig.text(
        0.045,
        0.053,
        "Each deadline uses the best of 12 original fixed policies on 512 pilot scenarios. "
        "Only fixed overlap can verify during motion.",
        size=9.6,
        color=MUTED,
    )
    return fig


def _joint(path):
    with path.open(newline="") as f:
        rows = {
            r["policy"]: r
            for r in csv.DictReader(f)
            if r["bank"] == "primary"
            and r["baseline"] == "overlap"
            and int(r["deadline_ms"]) == 12000
            and int(r["cost_ms"]) == 120
        }
    n = int(rows["overlap"]["n"])
    fig = _figure(
        "One request and one check per target, scheduled differently",
        f"Paired replay on {n:,} new scenarios   /   12 s deadline   /   Both adaptive policies choose when to check",
    )
    ax = fig.add_axes([0.205, 0.525, 0.744, 0.252])
    ax.set(
        xlim=(0, 1090),
        ylim=(-0.52, 3.52),
        yticks=range(4),
        yticklabels=["Overlap", "At dequeue", "Next inference", "Current motion"],
        xticks=[0, 600, 720, 840, 960],
        xticklabels=["0", "600", "720", "840", "960 ms"],
    )
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, colors=MUTED)
    ax.tick_params(axis="x", pad=4, labelsize=9)
    for t in [0, 600, 720, 840, 960]:
        ax.axvline(t, lw=0.95, color=RULE, zorder=0)
    for y, start, duration, color, text in [
        (3, 0, 840, GRAY, "840 ms"),
        (2, 0, 600, BLUE, "600 ms"),
        (1, 840, 120, ORANGE, "Check"),
        (0, 720, 120, TEAL, "Check"),
    ]:
        ax.barh(y, duration, left=start, height=0.73, color=color)
        ax.text(start + duration / 2, y, text, va="center", ha="center", color="white", size=10)
        if y < 2:
            ax.text(start + duration + 10, y, "Ready", va="center", color=color, weight="bold")
    for x, label, align in [
        (0.06, "Verification policy", "left"),
        (0.435, "Success", "right"),
        (0.666, "vs. overlap (pp)", "right"),
        (0.928, "Paired 95% CI (pp)", "right"),
    ]:
        fig.text(x, 0.412, label, ha=align, color=INK, weight="bold")
    _rule(fig, 0.387)
    labels = [
        ("revalidation", "Fixed at dequeue", GRAY),
        ("overlap", "Fixed overlap", TEAL),
        ("joint_online", "Online estimates", BLUE),
        ("joint_known", "Known parameters", ORANGE),
    ]
    for i, (key, label, color) in enumerate(labels):
        r = rows[key]
        y = 0.336 - i * 0.067
        fig.text(0.06, y, label, color=color, weight="bold")
        fig.text(0.435, y, f"{100 * float(r['success']):.2f}%", ha="right", color=INK)
        delta = "Reference" if key == "overlap" else f"{float(r['delta_pp']):+.2f}"
        ci = "—" if key == "overlap" else f"[{float(r['lo95']):+.2f}, {float(r['hi95']):+.2f}]"
        fig.text(0.666, y, delta, ha="right", color=INK)
        fig.text(0.928, y, ci, ha="right", color=INK)
    _rule(fig, 0.103)
    fig.text(
        0.045,
        0.043,
        "Example after the first target. The diagram omits controller overhead. "
        "Differences and confidence intervals use percentage points.",
        size=9.4,
        color=MUTED,
    )
    return fig


def plots(cells, out):
    """Keep the report entry point independent of whether a live run was collected."""
    _comparison(cells).savefig(out / "comparison.png", dpi=170)
    if (out / "joint.csv").is_file():
        _joint(out / "joint.csv").savefig(out / "joint.png", dpi=170)
