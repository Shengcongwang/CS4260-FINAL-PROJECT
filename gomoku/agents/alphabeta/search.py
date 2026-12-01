"""A Gomoku agent that deepens its alpha-beta search within a move budget.

Formerly alphabeta.py. Depends on engine/, agents.alphabeta.evaluation and
agents.alphabeta.tactics. Used directly by play.py and wrapped by
agents/registry.py, which sets MOVE_TIME_SECONDS before each move.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import inf
from time import perf_counter
from typing import NamedTuple

from agents.alphabeta.evaluation import evaluate as _evaluate
from agents.alphabeta.tactics import precheck_move, search_moves, symmetric_representatives, tactical_scan
from engine.game import Gomoku
from engine.moves import Move, nearby_moves


MOVE_TIME_SECONDS = 5.0
WIN_SCORE = 1_000_000  # Above 4 directions * 225 cells * 1,000 points per run.
CACHE_ENTRIES = 100_000
EXACT, LOWER, UPPER = range(3)


class _SearchEntry(NamedTuple):
    depth: int
    score: float
    bound: int
    move: Move | None = None


class _SearchTimeout(Exception):
    """The move deadline passed before a search iteration finished."""


@dataclass
class _SearchBudget:
    deadline: float
    nodes: int = 0
    cache_hits: int = 0
    table: dict[tuple[bytes, int, int], _SearchEntry] = field(default_factory=dict)

    def check(self) -> None:
        if perf_counter() >= self.deadline:
            raise _SearchTimeout


def _minimax(
    game: Gomoku, depth: int, alpha: float, beta: float, player: int, budget: _SearchBudget
) -> float:
    budget.check()
    budget.nodes += 1
    result = game.result
    if result is not None:
        return result * player * WIN_SCORE

    # Different move orders can reach the same board. The table lives for one
    # AI turn, and a shallower entry can still suggest which move to try first.
    key = (game.board.tobytes(), game.current_player, player)
    entry = budget.table.get(key)
    if entry is not None and entry.depth == depth:
        budget.cache_hits += 1
        if entry.bound == EXACT:
            return entry.score
        if entry.bound == LOWER:
            alpha = max(alpha, entry.score)
        else:
            beta = min(beta, entry.score)
        if alpha >= beta:
            return entry.score

    can_store = entry is not None or len(budget.table) < CACHE_ENTRIES
    if depth == 0:
        score = _evaluate(game, player)
        if entry is None and can_store:
            budget.table[key] = _SearchEntry(depth, score, EXACT)
        return score

    # A proven win needs no search and holds at every depth, so it is not stored.
    winner, forced_move, blocks = tactical_scan(game)
    if winner is not None:
        return winner * player * WIN_SCORE

    start_alpha, start_beta = alpha, beta
    maximizing = game.current_player == player
    best = -inf if maximizing else inf
    best_move = None
    # The restriction depends only on the board, so cached entries stay valid.
    if forced_move is not None:
        moves = [forced_move]
    else:
        moves = search_moves(game)
        if blocks:
            moves = [move for move in moves if move in blocks] or moves
    if entry is not None and entry.move is not None and entry.move in moves:
        moves.remove(entry.move)
        moves.insert(0, entry.move)

    for move in moves:
        child = game.copy()
        child.play(*move)
        score = _minimax(child, depth - 1, alpha, beta, player, budget)
        if maximizing:
            if score > best:
                best, best_move = score, move
            alpha = max(alpha, best)
        else:
            if score < best:
                best, best_move = score, move
            beta = min(beta, best)
        if alpha >= beta:
            break
    if can_store and (entry is None or entry.depth <= depth):
        bound = UPPER if best <= start_alpha else LOWER if best >= start_beta else EXACT
        if entry is not None and entry.depth == depth and entry.score == best:
            if (entry.bound == LOWER and bound == UPPER) or (entry.bound == UPPER and bound == LOWER):
                bound = EXACT
        budget.table[key] = _SearchEntry(depth, best, bound, best_move)
    return best


class AlphaBetaAgent:
    """Check immediate wins and forcing threes before searching."""

    def __init__(self, *, time_limit: float | None = None) -> None:
        """Use the given per-move budget in seconds, or the default budget."""
        self.time_limit = time_limit
        self.last_reason = ""
        self.last_depth = 0
        self.last_nodes = 0
        self.last_cache_hits = 0

    def choose_move(self, game: Gomoku) -> Move:
        """Choose a legal move without modifying the game."""
        if game.game_over:
            raise ValueError("Cannot choose a move after the game ends.")
        seconds = MOVE_TIME_SECONDS if self.time_limit is None else self.time_limit
        budget = _SearchBudget(perf_counter() + seconds)
        self.last_depth = 0
        self.last_nodes = 0
        self.last_cache_hits = 0
        if game.move_count == 0:
            center = game.size // 2 + 1
            self.last_reason = "opening"
            return center, center

        player = game.current_player
        move, reason, blocks = precheck_move(game, nearby_moves(game))
        if move is not None:
            self.last_reason = reason
            return move

        moves = search_moves(game)
        if blocks:
            moves = [move for move in moves if move in blocks]
        else:
            moves = symmetric_representatives(game, moves)
        best_move = moves[0]  # Fallback if even the first iteration times out.
        remaining = game.size ** 2 - game.move_count
        for depth in range(1, remaining + 1):
            iteration_move = moves[0]
            iteration_score = -inf
            try:
                for move in moves:
                    budget.check()
                    child = game.copy()
                    child.play(*move)
                    score = _minimax(child, depth - 1, iteration_score, WIN_SCORE, player, budget)
                    if score > iteration_score:
                        iteration_move, iteration_score = move, score
                    if iteration_score == WIN_SCORE:
                        break
                budget.check()
            except _SearchTimeout:
                break

            self.last_depth = depth
            best_move = iteration_move
            if abs(iteration_score) == WIN_SCORE:
                break
            # Try the previous iteration's best move first at the next depth.
            moves.remove(best_move)
            moves.insert(0, best_move)

        self.last_nodes = budget.nodes
        self.last_cache_hits = budget.cache_hits
        self.last_reason = "alpha-beta search" if self.last_depth else "search fallback"
        if blocks:
            self.last_reason = f"block alive three ({self.last_reason})"
        return best_move
