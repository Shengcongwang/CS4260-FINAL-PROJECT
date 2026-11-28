"""Baseline agents: RandomAgent and GreedyAgent (split out of agents.py).

Both pick from agents.base.candidate_moves; GreedyAgent also uses
engine.moves.winning_moves. Registered by name in agents/registry.py.
"""

from __future__ import annotations

import random

from agents.base import Agent, candidate_moves
from engine.moves import winning_moves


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
