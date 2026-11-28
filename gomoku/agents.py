"""Common agent interface, plus the baseline agents.

Every agent in the experiments is a subclass of Agent. The match runner in
match.py only ever calls start_game() and choose_move(), so anything that
follows this interface can be dropped into a tournament.
"""

from __future__ import annotations

import random
import time

import alphabeta
from alphabeta import AlphaBetaAgent
from engine.moves import nearby_moves, winning_moves


class Clock:
    """Per-move timer. Create one at the top of choose_move and poll expired()."""

    def __init__(self, time_limit=None):
        self.time_limit = time_limit
        self.start = time.perf_counter()

    def elapsed(self):
        return time.perf_counter() - self.start

    def expired(self):
        # time_limit=None means no limit
        return self.time_limit is not None and self.elapsed() >= self.time_limit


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

    def start_game(self, seed):
        """Called once before every game. Reset any state / RNG here."""

    def choose_move(self, game, time_limit=None):
        """Return (x, y), one-based like Gomoku.play. Must not take longer
        than time_limit seconds. game is a copy, so it is safe to modify."""
        raise NotImplementedError


class RandomAgent(Agent):
    """Baseline 1: uniformly random candidate move."""

    name = "random"

    def start_game(self, seed):
        self.rng = random.Random(seed)

    def choose_move(self, game, time_limit=None):
        return self.rng.choice(candidate_moves(game))


class GreedyAgent(Agent):
    """Baseline 2: looks one move ahead. Win if possible, otherwise block an
    immediate loss, otherwise play randomly."""

    name = "greedy"

    def start_game(self, seed):
        self.rng = random.Random(seed)

    def choose_move(self, game, time_limit=None):
        moves = candidate_moves(game)
        me = game.current_player
        wins = winning_moves(game, me, moves)
        if wins:
            return wins[0]
        blocks = winning_moves(game, -me, moves)
        if blocks:
            return blocks[0]
        return self.rng.choice(moves)


class AlphaBeta(Agent):
    """The alpha-beta agent from alphabeta.py behind the common interface."""

    name = "alphabeta"

    def start_game(self, seed):
        self.agent = AlphaBetaAgent()

    def choose_move(self, game, time_limit=None):
        # alphabeta.py reads its budget from a module constant, so set that
        # before each move. Leave some room so we do not hit the hard limit.
        if time_limit is not None:
            alphabeta.MOVE_TIME_SECONDS = time_limit * 0.9
        move = self.agent.choose_move(game)
        self.last_stats = {
            "depth": self.agent.last_depth,
            "nodes": self.agent.last_nodes,
            "cache_hits": self.agent.last_cache_hits,
        }
        return move


# name -> class. Add new agents here so run_match.py can find them.
AGENTS = {
    "random": RandomAgent,
    "greedy": GreedyAgent,
    "alphabeta": AlphaBeta,
}


def make_agent(name):
    if name not in AGENTS:
        raise ValueError(f"unknown agent '{name}', choose from {sorted(AGENTS)}")
    return AGENTS[name]()
