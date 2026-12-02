"""Scores, confidence intervals and averages from the game rows.

summarize() is the main function: one line per (board size, time limit,
agent, opponent). Everything else in the analysis is built from that.

Standard library only. Takes the rows from analysis/load.py. Used by
analyze.py and analysis/plots.py (which plots the summary).
"""

from __future__ import annotations

import csv
from math import sqrt


def wilson_interval(points, games, z=1.96):
    """95% confidence interval for a score of `points` out of `games`.

    We use the Wilson interval and not the usual p +- 1.96 * sqrt(p(1-p)/n)
    because that one gives a width of zero when an agent wins every game,
    which happens a lot against the baselines. A draw counts as half a win.
    """
    if games == 0:
        return 0.0, 1.0
    p = points / games
    denom = 1 + z * z / games
    center = (p + z * z / (2 * games)) / denom
    half = z * sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def summarize(rows):
    """One summary dict per (size, time_limit, agent, opponent).

    Every game is counted twice, once from each agent's side, so the line
    for A vs B and the line for B vs A always add up to the same games.
    """
    groups = {}
    for row in rows:
        for color, other in (("black", "white"), ("white", "black")):
            key = (row["size"], row["time_limit"], row[color], row[other])
            groups.setdefault(key, []).append((row, color))

    summary = []
    for (size, time_limit, agent, opponent), games in sorted(
            groups.items(), key=lambda item: (item[0][0], item[0][1] or 0, item[0][2], item[0][3])):
        n = len(games)
        wins = sum(row["winner"] == color for row, color in games)
        draws = sum(row["winner"] == "draw" for row, color in games)
        losses = n - wins - draws
        points = wins + 0.5 * draws
        low, high = wilson_interval(points, n)

        as_black = [row for row, color in games if color == "black"]
        # games this agent lost by breaking a rule, not by being outplayed
        forfeits = sum(row["reason"] in ("timeout", "illegal move") and row["winner"] != color
                       for row, color in games if row["winner"] != "draw")

        line = {
            "size": size,
            "time_limit": time_limit,
            "agent": agent,
            "opponent": opponent,
            "games": n,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "score": round(points / n, 4),
            "ci_low": round(low, 4),
            "ci_high": round(high, 4),
            "wins_as_black": sum(row["winner"] == "black" for row in as_black),
            "games_as_black": len(as_black),
            "forfeits": forfeits,
            "avg_moves": round(sum(row["moves"] for row, color in games) / n, 1),
            "avg_time": round(sum(row[color + "_avg_time"] for row, color in games) / n, 4),
            "max_time": round(max(row[color + "_max_time"] for row, color in games), 4),
        }

        # the agent's own search numbers (depth, nodes, simulations, ...),
        # averaged over the games where it reported them
        totals, counts = {}, {}
        for row, color in games:
            for name, value in row[color + "_stats"].items():
                totals[name] = totals.get(name, 0) + value
                counts[name] = counts.get(name, 0) + 1
        for name in sorted(totals):
            line["stat_" + name] = round(totals[name] / counts[name], 2)
        summary.append(line)
    return summary


def first_player_score(rows):
    """Black's score per (size, time_limit), over all games at that setting.

    Shows how big the first-move advantage is, which is why every opening is
    played with both colors.
    """
    groups = {}
    for row in rows:
        groups.setdefault((row["size"], row["time_limit"]), []).append(row)
    result = []
    for (size, time_limit), games in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1] or 0)):
        points = sum(1 if row["winner"] == "black" else 0.5 if row["winner"] == "draw" else 0
                     for row in games)
        result.append({"size": size, "time_limit": time_limit, "games": len(games),
                       "black_score": round(points / len(games), 4)})
    return result


def stat_names(summary):
    """All the stat_ columns that appear, e.g. ['stat_depth', 'stat_nodes']."""
    names = set()
    for line in summary:
        names.update(key for key in line if key.startswith("stat_"))
    return sorted(names)


def format_table(summary):
    """Plain-text results table, one line per (setting, agent, opponent)."""
    header = (f"{'board':>5} {'time':>6}  {'agent':<14} {'opponent':<14} {'games':>5} "
              f"{'W':>3} {'D':>3} {'L':>3}  {'score':>5}  {'95% CI':<13} {'forfeit':>7}  search")
    lines = [header, "-" * len(header)]
    for s in summary:
        time_text = "none" if s["time_limit"] is None else f"{s['time_limit']:g}s"
        ci = f"[{s['ci_low']:.2f}, {s['ci_high']:.2f}]"
        search = "  ".join(f"{key[5:]}={value:g}" for key, value in s.items()
                           if key.startswith("stat_"))
        lines.append(f"{s['size']:>5} {time_text:>6}  {s['agent']:<14} {s['opponent']:<14} "
                     f"{s['games']:>5} {s['wins']:>3} {s['draws']:>3} {s['losses']:>3}  "
                     f"{s['score']:>5.2f}  {ci:<13} {s['forfeits']:>7}  {search}")
    return "\n".join(lines)


def save_summary(summary, path):
    """Write the summary to a CSV. Stat columns that an agent lacks stay empty."""
    if not summary:
        return
    fields = [key for key in summary[0] if not key.startswith("stat_")] + stat_names(summary)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(summary)
