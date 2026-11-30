"""Agent registry used by run_match.py (split out of agents.py).

AlphaBeta adapts AlphaBetaAgent to the Agent interface in agents/base.py.
AGENTS maps command-line names to agent classes; make_agent builds one.
"""

from __future__ import annotations

from agents.alphabeta import search
from agents.alphabeta.search import AlphaBetaAgent
from agents.base import Agent
from agents.baselines import GreedyAgent, RandomAgent
from agents.mcts import MCTSAgent


# Both search agents think for this share of the time limit, so they get the
# same budget and neither hits the hard limit in the match runner.
TIME_MARGIN = 0.9


class AlphaBeta(Agent):
    """The alpha-beta agent from agents/alphabeta/search.py behind the common interface."""

    name = "alphabeta"

    def start_game(self, seed):
        self.agent = AlphaBetaAgent()

    def choose_move(self, game, time_limit=None):
        # search.py reads its budget from a module constant, so set that
        # before each move. Leave some room so we do not hit the hard limit.
        if time_limit is not None:
            search.MOVE_TIME_SECONDS = time_limit * TIME_MARGIN
        move = self.agent.choose_move(game)
        self.last_stats = {
            "depth": self.agent.last_depth,
            "nodes": self.agent.last_nodes,
            "cache_hits": self.agent.last_cache_hits,
        }
        self.last_reason = self.agent.last_reason
        return move


class MCTS(MCTSAgent):
    """The MCTS agent from agents/mcts.py with the same time margin as alpha-beta."""

    def choose_move(self, game, time_limit=None):
        if time_limit is not None:
            time_limit = time_limit * TIME_MARGIN
        return super().choose_move(game, time_limit)


# name -> class. Add new agents here so run_match.py can find them.
AGENTS = {
    "random": RandomAgent,
    "greedy": GreedyAgent,
    "alphabeta": AlphaBeta,
    "mcts": MCTS,
}


def make_agent(name):
    if name not in AGENTS:
        raise ValueError(f"unknown agent '{name}', choose from {sorted(AGENTS)}")
    return AGENTS[name]()
