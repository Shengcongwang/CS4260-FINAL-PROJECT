"""Run every matchup over a grid of board sizes and time limits.

A sweep is just play_series repeated for each (board size, time limit, pair
of agents). Results go into one folder:

    games.csv      one row per game (same columns as run_match.py --out)
    moves.csv      one row per move, only with save_moves=True
    metadata.json  the grid, the machine and the date, so a run can be repeated

Depends on experiments.match only. Agents are built through the make_agent
function that is passed in, so this module imports nothing from agents/.
Used by run_sweep.py.
"""

from __future__ import annotations

import itertools
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime

from experiments.match import MOVE_FIELDS, play_series, save_csv, score


def _git_commit():
    # which version of the code produced the results; "unknown" outside git
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_sweep(make_agent, agents, sizes, time_limits, games, out_dir, seed=0,
              save_moves=False, verbose=True):
    """Play `games` games for every pair of agents at every setting.

    agents is a list of registry names, and every pair of them plays. Games
    are written to out_dir/games.csv after each setting, so a run that is
    stopped halfway keeps what it finished. Returns all the game rows.
    """
    games_path = os.path.join(out_dir, "games.csv")
    if os.path.exists(games_path):
        # save_csv appends, so reusing a folder would mix two runs together
        raise ValueError(f"{games_path} already exists, pick a new --out folder")
    os.makedirs(out_dir, exist_ok=True)

    pairs = list(itertools.combinations(agents, 2))
    metadata = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "agents": list(agents),
        "sizes": list(sizes),
        "time_limits": list(time_limits),
        "games_per_setting": games,
        "seed": seed,
        "commit": _git_commit(),
        "python": sys.version.split()[0],
        "machine": platform.platform(),
        "processor": platform.processor(),
    }
    meta_path = os.path.join(out_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    all_rows = []
    start = time.perf_counter()
    setting = 0
    total = len(sizes) * len(time_limits) * len(pairs)
    for size in sizes:
        for time_limit in time_limits:
            for name_a, name_b in pairs:
                setting += 1
                # new agent objects every time so nothing carries over
                a = make_agent(name_a)
                b = make_agent(name_b)
                moves = [] if save_moves else None
                # a different seed range for every setting
                rows = play_series(a, b, size, time_limit, games,
                                   seed + 10_000 * setting, move_log=moves)
                save_csv(rows, games_path)
                if save_moves:
                    save_csv(moves, os.path.join(out_dir, "moves.csv"), MOVE_FIELDS)
                all_rows.extend(rows)

                if verbose:
                    points_a, played = score(rows, a.name)
                    minutes = (time.perf_counter() - start) / 60
                    print(f"[{setting}/{total}] {size}x{size} {time_limit}s  "
                          f"{a.name} {points_a} - {played - points_a} {b.name}"
                          f"   ({minutes:.1f} min so far)", flush=True)

    metadata["finished"] = datetime.now().isoformat(timespec="seconds")
    metadata["minutes"] = round((time.perf_counter() - start) / 60, 1)
    metadata["total_games"] = len(all_rows)
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    return all_rows
