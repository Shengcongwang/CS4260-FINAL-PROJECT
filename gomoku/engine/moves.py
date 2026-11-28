"""Candidate-move generation and immediate-win detection.

Split out of threats.py. Depends only on engine.game and NumPy. Used by the
agents (baselines, alpha-beta search and tactics) and experiments/rollouts.py.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from engine.game import DIRECTIONS, EMPTY, Gomoku


Move = tuple[int, int]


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
