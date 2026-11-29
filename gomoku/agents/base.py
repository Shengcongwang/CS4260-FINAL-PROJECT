"""Common agent interface (split out of agents.py).

Every agent in the experiments is a subclass of Agent. The match runner in
experiments/match.py only ever calls start_game() and choose_move(), so
anything that follows this interface can be dropped into a tournament.
"""

from __future__ import annotations

from engine.moves import nearby_moves


def candidate_moves(game):
    """Moves an agent is allowed to consider.

    All agents should get their moves from here so the comparison is fair:
    empty cells within two squares of an existing stone. On an empty board
    that set is empty, so we just return the center.
    """
    if game.move_count == 0:
        center = game.size // 2 + 1
        return [(center, center)]
    return nearby_moves(game)


class Agent:
    name = "agent"

    def __init__(self):
        # Numbers describing the last search (nodes, depth, simulations...).
        # The runner averages these over the game and writes them to the CSV.
        self.last_stats = {}
        # Optional text saying why the last move was chosen ("immediate win").
        # Only the per-move log records it; keep it out of last_stats, which is summed.
        self.last_reason = ""

    def start_game(self, seed):
        """Called once before every game. Reset any state / RNG here."""

    def choose_move(self, game, time_limit=None):
        """Return (x, y), one-based like Gomoku.play. Must not take longer
        than time_limit seconds. game is a copy, so it is safe to modify."""
        raise NotImplementedError
