"""Fixed opening positions for the experiments.

Each opening is a short list of (dx, dy) offsets from the center, played
alternately starting with Black. Offsets stay within 2 of the center so the
same openings work on 9x9, 11x11 and 15x15.

Every opening gets played twice with the agents swapping colors, so it does
not matter if an opening is a bit better for one color.

Standard library only. Used by experiments/match.py.
"""

OPENINGS = {
    "empty": [],
    "center": [(0, 0)],
    "direct": [(0, 0), (0, -1)],
    "diagonal": [(0, 0), (1, -1)],
    "direct-1": [(0, 0), (0, -1), (1, 1)],
    "direct-2": [(0, 0), (0, -1), (-1, 1)],
    "direct-3": [(0, 0), (0, -1), (2, 0)],
    "direct-4": [(0, 0), (0, -1), (1, -2)],
    "diagonal-1": [(0, 0), (1, -1), (1, 1)],
    "diagonal-2": [(0, 0), (1, -1), (-1, -1)],
    "diagonal-3": [(0, 0), (1, -1), (0, 2)],
    "diagonal-4": [(0, 0), (1, -1), (2, 0)],
}


def opening_moves(name, size):
    """Turn an opening into actual board coordinates for this board size."""
    center = size // 2 + 1
    return [(center + dx, center + dy) for dx, dy in OPENINGS[name]]
