"""Agent registry used by run_match.py (split out of agents.py).

AlphaBeta adapts AlphaBetaAgent to the Agent interface in agents/base.py.
AGENTS maps command-line names to agent classes; make_agent builds one.
"""

from __future__ import annotations

from agents.alphabeta import search
from agents.alphabeta.search import AlphaBetaAgent
from agents.base import Agent
from agents.baselines import GreedyAgent, RandomAgent


class AlphaBeta(Agent):
    """The alpha-beta agent from agents/alphabeta/search.py behind the common interface."""

    name = "alphabeta"

    def start_game(self, seed):
        self.agent = AlphaBetaAgent()

    def choose_move(self, game, time_limit=None):
        # search.py reads its budget from a module constant, so set that
        # before each move. Leave some room so we do not hit the hard limit.
        if time_limit is not None:
            search.MOVE_TIME_SECONDS = time_limit * 0.9
        move = self.agent.choose_move(game)
        self.last_stats = {
            "depth": self.agent.last_depth,
            "nodes": self.agent.last_nodes,
            "cache_hits": self.agent.last_cache_hits,
        }
        self.last_reason = self.agent.last_reason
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
