"""Score maximal contiguous runs with packed bit masks.

Leaf evaluation for agents/alphabeta/search.py. Depends only on engine.game.
"""

from __future__ import annotations

from functools import lru_cache

from engine.game import DIRECTIONS, Gomoku


RUN_POINTS = {
    (4, 2): 1_000,
    (4, 1): 100,
    (3, 2): 100,
    (3, 1): 10,
    (2, 2): 10,
}


@lru_cache(maxsize=None)
def _axis_masks(size: int) -> tuple[int, tuple[tuple[int, int, int], ...]]:
    occupied_bits = int.from_bytes(b"\x01" * (size * size), "little")
    masks = []
    for dx, dy in DIRECTIONS:
        if dy < 0:
            dx, dy = -dx, -dy  # Traverse each diagonal in increasing flat-index order.
        shift = 8 * (dy * size + dx)
        has_next = int.from_bytes(
            bytes(
                3 if 0 <= x + dx < size and 0 <= y + dy < size else 0
                for y in range(size)
                for x in range(size)
            ),
            "little",
        )
        masks.append((shift, has_next, has_next << shift))
    return occupied_bits, tuple(masks)


def _balance(mask: int, byte_count: int) -> int:
    """Count black minus white occurrences in a mask of run starts."""
    if not mask:
        return 0
    cells = mask.to_bytes(byte_count, "little")
    return cells.count(b"\x01") - cells.count(b"\x02")


def evaluate(game: Gomoku, player: int) -> int:
    """Score unfinished positions from the requested player's perspective."""
    byte_count = game.size * game.size
    low_bits, axes = _axis_masks(game.size)
    raw = int.from_bytes(game.board.data, "little")
    # The board stores 0/1/-1 as bytes. Reserve a separate bit in each byte
    # for each color, so shifts and intersections can score both at once.
    occupied = raw & low_bits
    white = raw & (low_bits << 1)
    stones = (occupied ^ (white >> 1)) | white
    empty_low = low_bits ^ occupied
    empty = empty_low | (empty_low << 1)
    score = 0

    for shift, has_next, has_previous in axes:
        next_stone = (stones >> shift) & has_next
        starts_two = stones & next_stone & ~((stones << shift) & has_previous)
        if not starts_two:
            continue

        # Each longer mask is a subset of the previous one. Subtract that
        # subset to score the full run exactly once, without counting substrings.
        starts_three = starts_two & (next_stone >> shift)
        starts_four = starts_three & (next_stone >> (2 * shift))
        left_open = (empty << shift) & has_previous
        next_empty = (empty >> shift) & has_next

        if starts_four:
            fours = starts_four & ~(next_stone >> (3 * shift))
            right_open = next_empty >> (3 * shift)
            score += _balance(fours & (left_open | right_open), byte_count) * RUN_POINTS[4, 1]
            score += _balance(fours & left_open & right_open, byte_count) * (RUN_POINTS[4, 2] - RUN_POINTS[4, 1])
        if starts_three:
            threes = starts_three ^ starts_four
            right_open = next_empty >> (2 * shift)
            score += _balance(threes & (left_open | right_open), byte_count) * RUN_POINTS[3, 1]
            score += _balance(threes & left_open & right_open, byte_count) * (RUN_POINTS[3, 2] - RUN_POINTS[3, 1])
        score += _balance((starts_two ^ starts_three) & left_open & (next_empty >> shift), byte_count) * RUN_POINTS[2, 2]

    return score * player
