"""Find winning points and contiguous opponent threats in Gomoku."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

import numpy as np

from game import DIRECTIONS, EMPTY, Gomoku


Move = tuple[int, int]
Run = tuple[int, tuple[Move, ...]]
WINDOW_WEIGHTS = np.array((0, 1, 24, 600, 20_000, 0))
# Each cell belongs to at most five windows in each direction. One tactical
# priority level must outweigh all the window scores for any single move.
TACTICAL_BONUS = 5 * len(DIRECTIONS) * int(WINDOW_WEIGHTS.max()) + 1


@lru_cache(maxsize=None)
def _move_layout(size: int) -> tuple[np.ndarray, tuple[Move, ...], np.ndarray]:
    """Cache center-first coordinates and each cell's two-square neighborhood."""
    center = size // 2
    rows, cols = np.divmod(np.arange(size * size), size)
    order = np.argsort(abs(rows - center) + abs(cols - center), kind="stable")
    coords = tuple((index % size + 1, index // size + 1) for index in order.tolist())
    nearby_rows = abs(rows[:, None] - rows[order]) <= 2
    nearby_cols = abs(cols[:, None] - cols[order]) <= 2
    return order, coords, nearby_rows & nearby_cols


def _nearby_indexes(flat_board: np.ndarray, order: np.ndarray, neighborhoods: np.ndarray) -> np.ndarray:
    """Return center-first indexes of empty cells adjacent to any stone's neighborhood."""
    occupied = np.flatnonzero(flat_board)
    nearby = np.any(neighborhoods[occupied], axis=0)
    return np.flatnonzero(nearby & (flat_board[order] == EMPTY))


def nearby_moves(game: Gomoku) -> list[Move]:
    """Find legal moves within two squares of a stone, including diagonals."""
    if game.game_over:
        return []
    order, coords, neighborhoods = _move_layout(game.size)
    indexes = _nearby_indexes(game.board.ravel(), order, neighborhoods)
    return [coords[index] for index in indexes.tolist()]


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


@lru_cache(maxsize=None)
def _five_cell_windows(size: int) -> np.ndarray:
    """Cache flat indexes for every five-cell window on a board of this size."""
    windows = []
    for y in range(size):
        for x in range(size):
            for dx, dy in DIRECTIONS:
                if 0 <= x + 4 * dx < size and 0 <= y + 4 * dy < size:
                    windows.append([(y + i * dy) * size + x + i * dx for i in range(5)])
    return np.asarray(windows, dtype=np.intp)


def _winning_cells(
    windows: np.ndarray, cells: np.ndarray, sums: np.ndarray, player: int
) -> set[int]:
    # A sum of +4 or -4 over five cells is four matching stones and one empty.
    matching = sums == 4 * player
    return set(windows[matching][cells[matching] == EMPTY].tolist())


def _winning_moves(board: np.ndarray, player: int, moves: list[Move]) -> list[Move]:
    if not moves or np.count_nonzero(board == player) < 4:
        return []
    size = len(board)
    windows = _five_cell_windows(size)
    cells = board.ravel()[windows]
    winning = _winning_cells(windows, cells, cells.sum(axis=1), player)
    return [(x, y) for x, y in moves if (y - 1) * size + x - 1 in winning]


def winning_moves(game: Gomoku, player: int, moves: list[Move] | None = None) -> list[Move]:
    """Find every nearby move that wins for player, including moves in a gap."""
    if moves is None:
        moves = nearby_moves(game)
    return _winning_moves(game.board, player, moves)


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
