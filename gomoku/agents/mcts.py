"""Monte Carlo Tree Search with tactical move ordering and short rollouts."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from functools import lru_cache
from math import isqrt, log, sqrt

from agents.alphabeta.evaluation import evaluate
from agents.alphabeta.tactics import precheck_move, search_moves, symmetric_representatives
from agents.base import Agent, candidate_moves
from engine.game import BLACK, DIRECTIONS, Gomoku
from engine.moves import Move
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


@lru_cache(maxsize=None)
def _rollout_axes(size: int) -> tuple[int, tuple[tuple[int, int, int], ...]]:
    """Use two bits per board byte and cache where five- and six-cell lines start."""
    low_bits = int.from_bytes(b"\x01" * (size * size), "little")
    axes = []
    for dx, dy in DIRECTIONS:
        if dy < 0:
            dx, dy = -dx, -dy
        masks = tuple(
            int.from_bytes(bytes(
                3 if 0 <= x + length * dx < size and 0 <= y + length * dy < size else 0
                for y in range(size)
                for x in range(size)
            ), "little")
            for length in (4, 5)
        )
        axes.append((8 * (dy * size + dx), *masks))
    return low_bits, tuple(axes)


def _move_from_bit(bit: int, size: int) -> Move:
    index = (bit.bit_length() - 1) // 8
    return index % size + 1, index // size + 1


def _rollout_tactics(position: Gomoku) -> tuple[int | None, Move | None, set[Move]]:
    """Return a proven winner, a required block, or blocks against forcing threes."""
    if position.move_count < 5:
        return None, None, set()

    low_bits, axes = _rollout_axes(position.size)
    raw = int.from_bytes(position.board.data, "little")
    occupied = raw & low_bits
    white = raw & (low_bits << 1)
    stones = (occupied ^ (white >> 1)) | white
    empty = low_bits ^ occupied
    empty |= empty << 1
    player = position.current_player
    friendly_bits = low_bits if player == BLACK else low_bits << 1
    wins = blocks = 0
    open_four = False

    for step, five_starts, six_starts in axes:
        first = stones >> step
        left_pair = stones & first
        if not left_pair:
            continue
        second, third, fourth = stones >> (2 * step), stones >> (3 * step), stones >> (4 * step)
        middle_pair = first & second
        right_pair = third & fourth

        if position.move_count >= 7:
            # The other four slots must all hold stones of the same color.
            targets = (
                (five_starts & middle_pair & right_pair)
                | ((five_starts & stones & second & right_pair) << step)
                | ((five_starts & left_pair & right_pair) << (2 * step))
                | ((five_starts & left_pair & second & fourth) << (3 * step))
                | ((five_starts & left_pair & second & third) << (4 * step))
            )
            wins |= targets & empty
            if wins & friendly_bits:
                return player, None, set()

        if wins or open_four:
            continue
        ends = six_starts & empty & (empty >> (5 * step))
        gap_one = ends & second & right_pair & (empty >> step)
        gap_two = ends & first & right_pair & (empty >> (2 * step))
        gap_three = ends & middle_pair & fourth & (empty >> (3 * step))
        gap_four = ends & middle_pair & third & (empty >> (4 * step))
        open_four = bool((gap_one | gap_two | gap_three | gap_four) & friendly_bits)
        if open_four:
            continue

        # An internal gap can be blocked at the gap or either outer end.
        blocks |= (
            (gap_one << step)
            | (gap_two << (2 * step))
            | (gap_three << (3 * step))
            | (gap_four << (4 * step))
            | (gap_two | gap_three | gap_four)
            | ((gap_one | gap_two | gap_three) << (5 * step))
        )

    if wins:
        if wins & (wins - 1):
            return -player, None, set()
        return None, _move_from_bit(wins, position.size), set()
    if open_four:
        return player, None, set()

    replies = set()
    while blocks:
        bit = blocks & -blocks
        replies.add(_move_from_bit(bit, position.size))
        blocks ^= bit
    return None, None, replies


@dataclass
class _Node:
    move: Move | None
    player_just_moved: int
    untried_moves: list[Move] | None = None
    children: list[_Node] = field(default_factory=list)
    visits: int = 0
    total_score: float = 0.0
    proven_result: int | None = None
    proven_move: Move | None = None
    snapshot: Gomoku | None = field(default=None, repr=False, compare=False)

    def record_result(self, result: float) -> None:
        """Record Black's utility on [-1, 1] from this node's perspective."""
        self.visits += 1
        self.total_score += (1 + result * self.player_just_moved) / 2


def _select_child(node: _Node) -> _Node:
    """Use UCT to select a tried move from the current player's perspective."""
    exploration = log(node.visits)

    def priority(child: _Node) -> float:
        if child.proven_result is not None:
            return (1 + child.proven_result * child.player_just_moved) / 2
        return child.total_score / child.visits + sqrt(exploration / child.visits)

    return max(node.children, key=priority)


def _search_replies(position: Gomoku) -> list[Move]:
    """Rank replies and respect forced tactics throughout the tree."""
    moves = search_moves(position)
    move, _, blocks = precheck_move(position, moves)
    if move is not None:
        return [move]
    return [move for move in moves if move in blocks] if blocks else moves


def _play_rollout_move(position: Gomoku, move: Move) -> None:
    """Place a known legal move after the tactics scan rules out a win."""
    x, y = move
    position.board[y - 1, x - 1] = position.current_player
    position.last_move = move
    position.move_count += 1
    if position.move_count == position.size ** 2:
        position.is_draw = True
    else:
        position.current_player = -position.current_player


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

        player = game.current_player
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
        root = _Node(None, -player, list(reversed(moves)))
        while self.simulation_limit is None or root.visits < self.simulation_limit:
            if self._simulate_once(game, root, clock) is None:
                break
            if root.proven_move is not None:
                break

        self.last_stats["simulations"] = root.visits
        if root.proven_move is not None:
            reason = "proven win (mcts search)"
            move = root.proven_move
        elif root.children:
            reason = "mcts search"
            move = max(root.children, key=lambda child: (
                child.proven_result != -player, child.visits, child.total_score / child.visits,
            )).move
        else:
            reason = "ranked fallback"
            move = moves[0]

        self.last_reason = f"block alive three ({reason})" if blocks else reason
        return move

    def _simulate_once(self, game: Gomoku, root: _Node, clock: Clock) -> _Node | None:
        if clock.expired():
            return None

        position = game
        node = root
        path = [root]
        while node.proven_result is None and not position.game_over:
            if clock.expired():
                return None
            # Rank replies only when the search revisits this position.
            if node.untried_moves is None:
                node.untried_moves = list(reversed(_search_replies(position)))
            # Explore the highest-ranked moves first and widen as visits accumulate.
            if node.untried_moves and (
                len(node.children) < 4 + isqrt(node.visits)
                or all(child.proven_result == node.player_just_moved for child in node.children)
            ):
                break
            node = _select_child(node)
            path.append(node)
            if node.proven_result is None:
                # Store a snapshot only when a node is first revisited.
                if node.snapshot is None:
                    snapshot = position.copy()
                    snapshot.play(*node.move)
                    node.snapshot = snapshot
                position = node.snapshot

        child = None
        result = node.proven_result
        if result is None:
            # The expansion and rollout mutate a copy of the cached position.
            position = position.copy()
            if not position.game_over:
                move = node.untried_moves[-1]
                mover = position.current_player
                position.play(*move)
                child = _Node(move, mover)
            result = self._rollout(position, clock, leaf=child)
        if result is None or clock.expired():
            return None

        # Commit the expansion only after a rollout produces a real result.
        if child is not None:
            node.untried_moves.pop()
            node.children.append(child)
            path.append(child)
        for visited in path:
            visited.record_result(result)
        leaf = path[-1]
        if len(path) > 1 and leaf.proven_result == leaf.player_just_moved:
            # One genuinely winning reply is enough to prove a win for its parent.
            path[-2].proven_result = leaf.proven_result
            path[-2].proven_move = leaf.move
        return leaf

    def _rollout(self, position: Gomoku, clock: Clock, *, leaf: _Node | None = None) -> float | None:
        """Simulate tactical replies and evaluate any unfinished position."""
        if clock.expired():
            return None
        if position.game_over:
            if leaf is not None:
                leaf.proven_result = position.result
            return position.result

        moves = candidate_moves(position)
        discovered = set(moves)
        occupied_y, occupied_x = position.board.nonzero()
        discovered.update((x + 1, y + 1) for x, y in zip(occupied_x.tolist(), occupied_y.tolist()))
        neighborhoods, move_ranks = _rollout_layout(position.size)
        plies = 0
        while not clock.expired():
            winner, move, blocks = _rollout_tactics(position)
            if winner is not None:
                # A later rollout result depends on randomly chosen replies.
                if leaf is not None and plies == 0:
                    leaf.proven_result = winner
                return None if clock.expired() else winner

            if plies == ROLLOUT_PLIES:
                # Resolve a forced block before scoring the resulting position.
                if move is not None:
                    _play_rollout_move(position, move)
                if position.game_over:
                    return None if clock.expired() else position.result
                score = evaluate(position, BLACK)
                # Reserve +/-1 for positions whose winner is known.
                return None if clock.expired() else 0.9 * score / (100 + abs(score))

            if move is None:
                move = self.rng.choice([reply for reply in moves if reply in blocks] if blocks else moves)
            _play_rollout_move(position, move)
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
