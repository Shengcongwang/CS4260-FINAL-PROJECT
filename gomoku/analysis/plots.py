"""Figures for the report. Needs matplotlib.

Both plots have the time limit on the x axis and one line per board size.
Board sizes keep the same color in every figure.

Takes the summary from analysis/metrics.summarize. Used by analyze.py.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # write files, never open a window
import matplotlib.pyplot as plt


# checked for colorblind separation; each board size also has its own marker shape
SIZE_COLORS = {9: "#257de0", 11: "#f47230", 15: "#00b894"}
SIZE_MARKERS = {9: "o", 11: "s", 15: "^"}
TEXT = "#333333"
GRID = "#dddddd"


def _new_axes():
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _time_axis(ax, limits):
    # time limits like 0.05, 0.2, 2 are spaced evenly instead of to scale,
    # otherwise the short ones are squeezed together at the left edge
    ax.set_xticks(range(len(limits)))
    ax.set_xticklabels([f"{t:g} s" for t in limits])
    ax.set_xlim(-0.3, len(limits) - 0.3)
    ax.set_xlabel("Time limit per move", color=TEXT)


def _finish(fig, ax, title, path):
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    ax.legend(title="Board", frameon=False, fontsize=8, title_fontsize=8,
              loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_scores(summary, agent, opponent, path):
    """Score of `agent` against `opponent` for each time limit and board size.

    The bars on each point are the 95% confidence interval. The dashed line
    at 0.5 is an even match. Returns False if there is nothing to plot.
    """
    lines = [s for s in summary
             if s["agent"] == agent and s["opponent"] == opponent and s["time_limit"] is not None]
    if not lines:
        return False
    limits = sorted({s["time_limit"] for s in lines})
    sizes = sorted({s["size"] for s in lines})

    fig, ax = _new_axes()
    ax.axhline(0.5, color="#999999", linewidth=1, linestyle="--")
    ax.text(len(limits) - 0.32, 0.5, "even", color="#777777", fontsize=7, va="bottom", ha="right")
    for i, size in enumerate(sizes):
        points = sorted((s for s in lines if s["size"] == size), key=lambda s: s["time_limit"])
        # shift each board size sideways a little so the error bars don't overlap
        xs = [limits.index(s["time_limit"]) + (i - (len(sizes) - 1) / 2) * 0.06 for s in points]
        ys = [s["score"] for s in points]
        below = [s["score"] - s["ci_low"] for s in points]
        above = [s["ci_high"] - s["score"] for s in points]
        ax.errorbar(xs, ys, yerr=[below, above], color=SIZE_COLORS[size],
                    marker=SIZE_MARKERS[size], markersize=6, linewidth=2,
                    elinewidth=1, capsize=3, label=f"{size}x{size}")

    _time_axis(ax, limits)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel(f"Score of {agent}", color=TEXT)
    games = lines[0]["games"]
    _finish(fig, ax, f"{agent} vs {opponent}: score by time limit ({games} games per point)", path)
    return True


def plot_stat(summary, agent, stat, path):
    """Average of one search number (e.g. stat_depth) for each time limit.

    An agent reports the same numbers whoever it plays, so the points are
    averaged over all of its opponents. Returns False if there is no data.
    """
    lines = [s for s in summary
             if s["agent"] == agent and stat in s and s["time_limit"] is not None]
    if not lines:
        return False
    limits = sorted({s["time_limit"] for s in lines})
    sizes = sorted({s["size"] for s in lines})

    fig, ax = _new_axes()
    highest = 0.0
    for size in sizes:
        xs, ys = [], []
        for limit in limits:
            values = [s[stat] for s in lines if s["size"] == size and s["time_limit"] == limit]
            if values:
                xs.append(limits.index(limit))
                ys.append(sum(values) / len(values))
        highest = max(highest, max(ys))
        ax.plot(xs, ys, color=SIZE_COLORS[size], marker=SIZE_MARKERS[size],
                markersize=6, linewidth=2, label=f"{size}x{size}")

    _time_axis(ax, limits)
    ax.set_ylim(0, highest * 1.1 or 1)
    name = stat[5:].replace("_", " ")
    ax.set_ylabel(f"Average {name} per move", color=TEXT)
    _finish(fig, ax, f"{agent}: {name} by time limit", path)
    return True
