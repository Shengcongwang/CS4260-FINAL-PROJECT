"""Find winning points and contiguous opponent threats in Gomoku.

Alpha-beta-specific part of the old threats.py: search_moves ordering,
symmetry pruning and open-three detection. Move generation and win checks
were split out into engine/moves.py. Used by agents/alphabeta/search.py.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from engine.game import DIRECTIONS, EMPTY, Gomoku
from engine.moves import Move, _five_cell_windows, _move_layout, _nearby_indexes


Run = tuple[int, tuple[Move, ...]]
WINDOW_WEIGHTS = np.array((0, 1, 24, 600, 20_000, 0))
# Each cell belongs to at most five windows in each direction. One tactical
# priority level must outweigh all the window scores for any single move.
TACTICAL_BONUS = 5 * len(DIRECTIONS) * int(WINDOW_WEIGHTS.max()) + 1


def _run_through(
    board: list[list[int]], player: int, x: int, y: int, dx: int, dy: int
) -> Run:
    """Count a run through an actual or hypothetical stone at zero-based x, y."""
    size = len(board)
    length = 1
    open_ends = []
    for sign in (-1, 1):
        step_x, step_y = sign * dx, sign * dy
        end_x, end_y = x + step_x, y + step_y
        while 0 <= end_x < size and 0 <= end_y < size:
            cell = board[end_y][end_x]
            if cell != player:
                if cell == EMPTY:
                    open_ends.append((end_x + 1, end_y + 1))
                break
            length += 1
            end_x += step_x
            end_y += step_y
    return length, tuple(open_ends)


def search_moves(game: Gomoku) -> list[Move]:
    """Return all nearby moves, with wins and blocks ordered first."""
    if game.game_over:
        return []
    flat_board = game.board.ravel()
    order, coords, neighborhoods = _move_layout(game.size)
    indexes = _nearby_indexes(flat_board, order, neighborhoods)
    if len(indexes) < 2:
        return [coords[index] for index in indexes.tolist()]

    windows = _five_cell_windows(game.size)
    cells = flat_board[windows]
    sums = cells.sum(axis=1, dtype=np.int8)

    # A window with both colors cannot become a five. Among uncontested
    # windows, prioritize near-complete lines, including gapped ones.
    lengths = np.abs(sums)
    stones_in_window = (cells != EMPTY).sum(axis=1, dtype=np.int8)
    weights = np.where(lengths == stones_in_window, WINDOW_WEIGHTS[lengths], 0)
    scores = np.bincount(windows.ravel(), weights=np.repeat(weights, 5), minlength=flat_board.size)

    for player, bonus in ((game.current_player, 2 * TACTICAL_BONUS), (-game.current_player, TACTICAL_BONUS)):
        matching = sums == 4 * player
        targets = windows[matching][cells[matching] == EMPTY]
        # Repeated targets from overlapping windows receive the bonus once.
        scores[targets] += bonus

    # The stable sort keeps the center-first order among equal-scoring moves.
    ranked = indexes[np.argsort(-scores[order[indexes]], kind="stable")]
    return [coords[index] for index in ranked.tolist()]


def symmetric_representatives(game: Gomoku, moves: list[Move]) -> list[Move]:
    """Keep the first move in each rotation or reflection of this position."""
    size = game.size
    board = game.board.ravel()
    layout = np.arange(board.size).reshape(game.board.shape)
    symmetries = []
    for reflected in (False, True):
        base = np.fliplr(layout) if reflected else layout
        for turns in range(4):
            if not reflected and turns == 0:
                continue
            transform = np.rot90(base, turns).ravel()
            if np.array_equal(board, board[transform]):
                symmetries.append(transform)
    if not symmetries:
        return moves

    representatives = []
    seen = set()
    for x, y in moves:
        cell = (y - 1) * size + x - 1
        if cell not in seen:
            representatives.append((x, y))
            seen.update(int(transform[cell]) for transform in symmetries)
    return representatives


def iter_runs(board: list[list[int]], player: int) -> Iterator[Run]:
    """Yield each maximal contiguous run of two or more stones once per direction."""
    size = len(board)
    for y, row in enumerate(board):
        for x, cell in enumerate(row):
            if cell != player:
                continue
            for dx, dy in DIRECTIONS:
                previous_x, previous_y = x - dx, y - dy
                if (
                    0 <= previous_x < size
                    and 0 <= previous_y < size
                    and board[previous_y][previous_x] == player
                ):
                    continue
                next_x, next_y = x + dx, y + dy
                if (
                    0 <= next_x < size
                    and 0 <= next_y < size
                    and board[next_y][next_x] == player
                ):
                    yield _run_through(board, player, x, y, dx, dy)


def iter_forcing_threes(
    board: list[list[int]], player: int
) -> Iterator[tuple[tuple[Move, Move], tuple[Move, ...]]]:
    """Yield (both ends, extending moves) for threes that can make a two-ended four."""
    size = len(board)
    for length, ends in iter_runs(board, player):
        if length != 3 or len(ends) != 2:
            continue
        before, after = ends
        # The two empty ends are four steps apart along the run's direction.
        dx = (after[0] - before[0]) // 4
        dy = (after[1] - before[1]) // 4
        extensions = []
        for (x, y), sign in ((before, -1), (after, 1)):
            outer_x = x + sign * dx
            outer_y = y + sign * dy
            if 1 <= outer_x <= size and 1 <= outer_y <= size and board[outer_y - 1][outer_x - 1] == EMPTY:
                extensions.append((x, y))
        if extensions:
            yield (before, after), tuple(extensions)
