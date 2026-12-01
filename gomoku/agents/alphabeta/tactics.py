"""Find winning points and threats that can create a two-ended four.

Alpha-beta-specific part of the old threats.py: search_moves ordering,
symmetry pruning and open-three detection. Move generation and win checks
were split out into engine/moves.py. Used by agents/alphabeta/search.py.
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

import numpy as np

from engine.game import BLACK, DIRECTIONS, EMPTY, Gomoku
from engine.moves import Move, _five_cell_windows, _move_layout, _nearby_indexes, _winning_cells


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


@lru_cache(maxsize=None)
def _six_cell_windows(size: int) -> np.ndarray:
    return np.asarray([
        [(y + i * dy) * size + x + i * dx for i in range(6)]
        for y in range(size)
        for x in range(size)
        for dx, dy in DIRECTIONS
        if 0 <= x + 5 * dx < size and 0 <= y + 5 * dy < size
    ], dtype=np.intp).reshape(-1, 6)


def _forcing_three_moves(board: np.ndarray) -> Iterator[tuple[int, tuple[Move, ...], Move]]:
    """Scan both colors for (player, blocking moves, extension) in each window."""
    size = len(board)
    windows = _six_cell_windows(size)
    cells = board.ravel()[windows]
    middle = cells[:, 1:-1]
    sums = middle[:, 0] + middle[:, 1] + middle[:, 2] + middle[:, 3]
    # Empty ends and a middle sum of +/-3 imply three same-color stones and one gap.
    matches = (cells[:, 0] == EMPTY) & (cells[:, -1] == EMPTY) & (np.abs(sums) == 3)
    for match in matches.nonzero()[0].tolist():
        indexes = windows[match].tolist()
        gap_offset = middle[match].tolist().index(EMPTY) + 1
        gap = indexes[gap_offset]
        # Keep the two adjacent defenses for a contiguous three.
        if gap_offset == 1:
            blocks = (gap, indexes[-1])
        elif gap_offset == 4:
            blocks = (indexes[0], gap)
        else:
            blocks = (indexes[0], gap, indexes[-1])

        yield (
            int(sums[match]) // 3,
            tuple((index % size + 1, index // size + 1) for index in blocks),
            (gap % size + 1, gap // size + 1),
        )


def iter_forcing_threes(
    board: list[list[int]], player: int
) -> Iterator[tuple[tuple[Move, ...], tuple[Move, ...]]]:
    """Yield (blocking moves, extending moves) grouped by forcing three."""
    groups: dict[tuple[Move, ...], list[Move]] = {}
    for owner, blocks, extension in _forcing_three_moves(np.asarray(board)):
        if owner == player:
            groups.setdefault(blocks, []).append(extension)
    for blocks, extensions in groups.items():
        yield blocks, tuple(sorted(extensions, key=blocks.index))


def precheck_move(game: Gomoku, candidates: list[Move]) -> tuple[Move | None, str, set[Move]]:
    """From all nearby candidates, return a forced move and reason or blocking options."""
    # Black can first have three stones after five moves and four after seven.
    if game.move_count < 5:
        return None, "", set()

    player = game.current_player
    size = game.size
    if game.move_count >= 7:
        windows = _five_cell_windows(size)
        cells = game.board.ravel()[windows]
        sums = cells.sum(axis=1, dtype=np.int8)
        for owner, reason in ((player, "immediate win"), (-player, "block alive four")):
            targets = _winning_cells(windows, cells, sums, owner)
            if targets:
                move = next((x, y) for x, y in candidates if (y - 1) * size + x - 1 in targets)
                return move, reason, set()

    extensions = set()
    blocks = set()
    for owner, defense, extension in _forcing_three_moves(game.board):
        if owner == player:
            extensions.add(extension)
        else:
            blocks.update(defense)
    if extensions:
        return next(move for move in candidates if move in extensions), "create open four", set()
    return None, "", blocks


@lru_cache(maxsize=None)
def _scan_axes(size: int) -> tuple[int, tuple[tuple[int, int, int], ...]]:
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


def tactical_scan(position: Gomoku) -> tuple[int | None, Move | None, set[Move]]:
    """Return a proven winner, a required block, or blocks against forcing threes."""
    if position.move_count < 5:
        return None, None, set()

    low_bits, axes = _scan_axes(position.size)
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
