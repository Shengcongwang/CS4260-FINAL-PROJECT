"""Read a games.csv written by run_match.py or run_sweep.py.

Standard library only. Used by analyze.py.
"""

from __future__ import annotations

import csv
import json
import os


INT_FIELDS = ("size", "seed", "result", "moves", "black_overtime", "white_overtime")
FLOAT_FIELDS = ("black_avg_time", "black_max_time", "white_avg_time", "white_max_time")


def load_games(path):
    """Return the game rows as dicts with numbers converted from text.

    path is a games.csv file or a results folder that contains one.
    black_stats / white_stats are turned back into dicts.
    """
    if os.path.isdir(path):
        path = os.path.join(path, "games.csv")
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            for key in INT_FIELDS:
                row[key] = int(row[key])
            for key in FLOAT_FIELDS:
                row[key] = float(row[key])
            # an empty time_limit means the game had no limit
            row["time_limit"] = float(row["time_limit"]) if row["time_limit"] else None
            row["black_stats"] = json.loads(row["black_stats"] or "{}")
            row["white_stats"] = json.loads(row["white_stats"] or "{}")
            rows.append(row)
    return rows
