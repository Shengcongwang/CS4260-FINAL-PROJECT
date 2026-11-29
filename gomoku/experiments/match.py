"""Run games between two agents and log the results.

play_game   - one game, returns a dict (one row of the results CSV)
play_series - many games over the fixed openings, colors swapped
save_csv    - append rows to a CSV file (game rows, or move rows with MOVE_FIELDS)

Pass a list as move_log to play_game or play_series to also collect one row
per played move (MOVE_FIELDS). With move_log=None nothing extra is recorded.

Depends on engine.game and experiments.openings. Agents are passed in, so
this module imports nothing from agents/. Used by run_match.py.
"""

from __future__ import annotations

import csv
import json
import os
import time

from engine.game import BLACK, WHITE, Gomoku, InvalidMove
from experiments.openings import OPENINGS, opening_moves


# A move may run this many seconds over the limit before it counts as a
# forfeit. Agents can only check the clock between node expansions or
# rollouts, so they always overshoot by a little.
SLACK = 0.05

FIELDS = [
    "size", "time_limit", "opening", "seed", "black", "white",
    "winner", "result", "reason", "moves",
    "black_avg_time", "black_max_time", "black_overtime",
    "white_avg_time", "white_max_time", "white_overtime",
    "black_stats", "white_stats", "move_list",
]

# One row per played move. seed joins a move row to its game row within a
# series. stats is that move's last_stats as JSON; reason is last_reason.
MOVE_FIELDS = [
    "size", "time_limit", "seed", "ply", "color", "agent",
    "move", "time_used", "reason", "stats",
]


def play_game(black, white, size=9, time_limit=None, opening="empty", seed=0, slack=SLACK,
              move_log=None):
    """Play one game and return a result row.

    result is from Black's point of view: +1 Black won, -1 White won, 0 draw.
    reason is how the game ended: "five", "draw", "illegal move" or "timeout".
    An agent that plays an illegal move or goes over time_limit + slack
    loses the game immediately.

    If move_log is a list, a MOVE_FIELDS dict is appended to it for every
    move an agent plays. Opening stones and the forfeited move are not logged.
    """
    game = Gomoku(size)
    history = []
    for move in opening_moves(opening, size):
        game.play(*move)
        history.append(move)

    agents = {BLACK: black, WHITE: white}
    black.start_game(seed)
    white.start_game(seed + 1)

    times = {BLACK: [], WHITE: []}
    overtime = {BLACK: 0, WHITE: 0}
    stats = {BLACK: {}, WHITE: {}}
    forfeit = None

    while not game.game_over:
        player = game.current_player
        agent = agents[player]

        start = time.perf_counter()
        move = agent.choose_move(game.copy(), time_limit)
        used = time.perf_counter() - start
        times[player].append(used)

        # add up whatever the agent reported so we can average it later
        for key, value in getattr(agent, "last_stats", {}).items():
            stats[player][key] = stats[player].get(key, 0) + value

        if time_limit is not None and used > time_limit:
            overtime[player] += 1
            if used > time_limit + slack:
                forfeit = (player, "timeout")
                break

        try:
            game.play(*move)
        except (InvalidMove, TypeError):
            forfeit = (player, "illegal move")
            break
        history.append(move)

        if move_log is not None:
            move_log.append({
                "size": size,
                "time_limit": time_limit,
                "seed": seed,
                "ply": game.move_count,  # opening stones count too
                "color": "black" if player == BLACK else "white",
                "agent": agent.name,
                "move": f"{move[0]},{move[1]}",
                "time_used": round(used, 5),
                "reason": getattr(agent, "last_reason", ""),
                "stats": json.dumps(getattr(agent, "last_stats", {})),
            })

    if forfeit is not None:
        loser, reason = forfeit
        result = -loser
    else:
        result = game.result
        reason = "five" if game.winner is not None else "draw"

    row = {
        "size": size,
        "time_limit": time_limit,
        "opening": opening,
        "seed": seed,
        "black": black.name,
        "white": white.name,
        "winner": {BLACK: "black", WHITE: "white", 0: "draw"}[result],
        "result": result,
        "reason": reason,
        "moves": game.move_count,
        # moves in the order played, Black first: "5,5 5,4 6,6 ..."
        "move_list": " ".join(f"{x},{y}" for x, y in history),
    }
    for player, color in ((BLACK, "black"), (WHITE, "white")):
        n = len(times[player])
        row[color + "_avg_time"] = round(sum(times[player]) / n, 5) if n else 0
        row[color + "_max_time"] = round(max(times[player]), 5) if n else 0
        row[color + "_overtime"] = overtime[player]
        averages = {key: round(total / n, 2) for key, total in stats[player].items()}
        row[color + "_stats"] = json.dumps(averages)
    return row


def play_series(agent_a, agent_b, size=9, time_limit=None, games=20, seed=0, verbose=False,
                move_log=None):
    """Play `games` games between two agents.

    Games come in pairs: the same opening, once with A as Black and once
    with B as Black. We go through the openings in order and start over when
    we run out, so `games` should be even. Every game gets its own seed.
    move_log is passed to every play_game call.
    """
    names = list(OPENINGS)
    rows = []
    pair = 0
    while len(rows) < games:
        opening = names[pair % len(names)]
        for black, white in ((agent_a, agent_b), (agent_b, agent_a)):
            # +2 per game because play_game uses seed and seed + 1
            game_seed = seed + 2 * len(rows)
            row = play_game(black, white, size, time_limit, opening, game_seed,
                            move_log=move_log)
            rows.append(row)
            if verbose:
                print(f"game {len(rows):3d}  {opening:11s} {row['black']} (B) vs "
                      f"{row['white']} (W): {row['winner']} by {row['reason']} "
                      f"in {row['moves']} moves")
        pair += 1
    return rows


def score(rows, name):
    """Points for one agent: win = 1, draw = 0.5. Returns (points, games)."""
    points = 0.0
    played = 0
    for row in rows:
        if name not in (row["black"], row["white"]):
            continue
        played += 1
        if row["winner"] == "draw":
            points += 0.5
        elif row[row["winner"]] == name:
            points += 1
    return points, played


def save_csv(rows, path, fields=FIELDS):
    """Append rows to path, writing the header first if the file is new.

    Use fields=MOVE_FIELDS for the rows collected in a move_log.
    """
    new_file = not os.path.exists(path)
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
