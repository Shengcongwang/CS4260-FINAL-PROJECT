"""Monte Carlo Tree Search with tactical move ordering and short rollouts."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import lru_cache
from math import isqrt, log, sqrt

from agents.alphabeta.evaluation import evaluate
from agents.alphabeta.tactics import precheck_move, search_moves, symmetric_representatives
from agents.base import Agent, candidate_moves
from engine.game import BLACK, Gomoku
from engine.moves import Move, winning_moves
from utils.timing import Clock


DEFAULT_TIME_LIMIT_SECONDS = 5.0
ROLLOUT_PLIES = 6


@lru_cache(maxsize=None)
def _rollout_layout(size: int) -> tuple[dict[Move, frozenset[Move]], dict[Move, int]]:
    """Cache the two-square neighborhoods and the candidate move order."""
    neighborhoods = {
        (x, y): frozenset(
            (nx, ny)
            for ny in range(max(1, y - 2), min(size, y + 2) + 1)
            for nx in range(max(1, x - 2), min(size, x + 2) + 1)
        )
        for y in range(1, size + 1)
        for x in range(1, size + 1)
    }
    center = size // 2 + 1
    ordered_moves = sorted(neighborhoods, key=lambda move: abs(move[0] - center) + abs(move[1] - center))
    return neighborhoods, {move: rank for rank, move in enumerate(ordered_moves)}


@dataclass
class _Node:
    move: Move | None
    player_just_moved: int
    untried_moves: list[Move] | None = None
    children: list[_Node] = field(default_factory=list)
    visits: int = 0
    total_score: float = 0.0

    def record_result(self, result: float) -> None:
        """Record Black's utility on [-1, 1] from this node's perspective."""
        self.visits += 1
        self.total_score += (1 + result * self.player_just_moved) / 2


def _select_child(node: _Node) -> _Node:
    """Use UCT to select a tried move from the current player's perspective."""
    exploration = log(node.visits)

    def priority(child: _Node) -> float:
        return child.total_score / child.visits + sqrt(exploration / child.visits)

    return max(node.children, key=priority)


def _search_replies(position: Gomoku) -> list[Move]:
    """Rank replies and respect forced tactics throughout the tree."""
    moves = search_moves(position)
    move, _, blocks = precheck_move(position, moves)
    if move is not None:
        return [move]
    return [move for move in moves if move in blocks] if blocks else moves


class MCTSAgent(Agent):
    """Build a search tree within a per-move time or simulation budget."""

    name = "mcts"

    def __init__(self, *, simulation_limit: int | None = None):
        if simulation_limit is not None and simulation_limit < 1:
            raise ValueError("The simulation limit must be at least one.")
        super().__init__()
        self.simulation_limit = simulation_limit
        self.rng = random.Random(0)

    def start_game(self, seed):
        self.rng.seed(seed)

    def choose_move(self, game, time_limit=None):
        if game.game_over:
            raise ValueError("Cannot choose a move after the game ends.")

        clock = Clock(DEFAULT_TIME_LIMIT_SECONDS if time_limit is None else time_limit)
        self.last_stats = {"simulations": 0}
        moves = candidate_moves(game)
        if game.move_count == 0:
            self.last_reason = "opening"
            return moves[0]

        move, reason, blocks = precheck_move(game, moves)
        if move is not None:
            self.last_reason = reason
            return move

        moves = search_moves(game)
        if blocks:
            moves = [move for move in moves if move in blocks]
        else:
            moves = symmetric_representatives(game, moves)

        # The root represents the position left by the previous player.
        root = _Node(None, -game.current_player, list(reversed(moves)))
        while self.simulation_limit is None or root.visits < self.simulation_limit:
            if self._simulate_once(game, root, clock) is None:
                break

        self.last_stats["simulations"] = root.visits
        if root.children:
            reason = "mcts search"
            move = max(root.children, key=lambda child: (child.visits, child.total_score / child.visits)).move
        else:
            reason = "ranked fallback"
            move = moves[0]

        self.last_reason = f"block alive three ({reason})" if blocks else reason
        return move

    def _simulate_once(self, game: Gomoku, root: _Node, clock: Clock) -> _Node | None:
        if clock.expired():
            return None

        position = game.copy()
        node = root
        path = [root]
        while not position.game_over:
            if clock.expired():
                return None
            # Rank replies only when the search revisits this position.
            if node.untried_moves is None:
                node.untried_moves = list(reversed(_search_replies(position)))
            # Explore the highest-ranked moves first and widen as visits accumulate.
            if node.untried_moves and len(node.children) < 4 + isqrt(node.visits):
                break
            node = _select_child(node)
            position.play(*node.move)
            path.append(node)

        child = None
        if not position.game_over:
            move = node.untried_moves[-1]
            mover = position.current_player
            position.play(*move)
            child = _Node(move, mover)

        result = self._rollout(position, clock)
        if result is None:
            return None

        # Commit the expansion only after a rollout produces a real result.
        if child is not None:
            node.untried_moves.pop()
            node.children.append(child)
            path.append(child)
        for visited in path:
            visited.record_result(result)
        return path[-1]

    def _rollout(self, position: Gomoku, clock: Clock) -> float | None:
        """Simulate tactical replies and evaluate any unfinished position."""
        if clock.expired():
            return None
        if position.game_over:
            return position.result

        moves = candidate_moves(position)
        discovered = set(moves)
        occupied_y, occupied_x = position.board.nonzero()
        discovered.update((x + 1, y + 1) for x, y in zip(occupied_x.tolist(), occupied_y.tolist()))
        neighborhoods, move_ranks = _rollout_layout(position.size)
        plies = 0
        while not clock.expired():
            move, reason, blocks = precheck_move(position, moves)
            if reason in ("immediate win", "create open four"):
                # A two-ended four survives any single block after the win checks.
                return None if clock.expired() else position.current_player
            if reason == "block alive four" and len(winning_moves(position, -position.current_player, moves)) > 1:
                return None if clock.expired() else -position.current_player

            if plies == ROLLOUT_PLIES:
                # Resolve a forced block before scoring the resulting position.
                if move is not None:
                    position.play(*move)
                if position.game_over:
                    return None if clock.expired() else position.result
                score = evaluate(position, BLACK)
                # Reserve +/-1 for positions whose winner is known.
                return None if clock.expired() else 0.9 * score / (100 + abs(score))

            if move is None:
                move = self.rng.choice([reply for reply in moves if reply in blocks] if blocks else moves)
            position.play(*move)
            if position.game_over:
                return None if clock.expired() else position.result
            moves.remove(move)
            plies += 1

            # Only the new stone can expose empty cells beyond the current candidates.
            new_moves = neighborhoods[move] - discovered
            if new_moves:
                discovered.update(new_moves)
                moves.extend(new_moves)
                moves.sort(key=move_ranks.__getitem__)
        return None
