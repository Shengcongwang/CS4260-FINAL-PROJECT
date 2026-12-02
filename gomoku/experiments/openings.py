"""Fixed opening positions for the experiments.

Each opening is a short list of (dx, dy) offsets from the center, played
alternately starting with Black. Offsets stay within 2 of the center so the
same openings work on 9x9, 11x11 and 15x15.

There are 30 openings: 4 short ones (0 to 2 stones) and the 26 standard
three-stone Renju openings. In those, Black is on the center, White is next
to it (straight above for the 13 "direct" ones, up and to the right for the
13 "diagonal" ones) and Black's second stone is somewhere in the middle 5x5.
There are 13 of each because that is how many places the third stone can go
once mirror images are counted only once.

Every opening gets played twice with the agents swapping colors, so it does
not matter if an opening is a bit better for one color.

Standard library only. Used by experiments/match.py.
"""

OPENINGS = {
    "empty": [],
    "center": [(0, 0)],
    "direct": [(0, 0), (0, -1)],
    "diagonal": [(0, 0), (1, -1)],
    # direct: White straight above the center. Mirroring left-right gives the
    # same position, so the third stone only uses dx >= 0.
    "direct-1": [(0, 0), (0, -1), (1, 1)],
    "direct-2": [(0, 0), (0, -1), (1, 0)],
    "direct-3": [(0, 0), (0, -1), (2, 0)],
    "direct-4": [(0, 0), (0, -1), (1, -2)],
    "direct-5": [(0, 0), (0, -1), (0, -2)],
    "direct-6": [(0, 0), (0, -1), (0, 1)],
    "direct-7": [(0, 0), (0, -1), (0, 2)],
    "direct-8": [(0, 0), (0, -1), (1, -1)],
    "direct-9": [(0, 0), (0, -1), (1, 2)],
    "direct-10": [(0, 0), (0, -1), (2, -2)],
    "direct-11": [(0, 0), (0, -1), (2, -1)],
    "direct-12": [(0, 0), (0, -1), (2, 1)],
    "direct-13": [(0, 0), (0, -1), (2, 2)],
    # diagonal: White up and to the right. Mirroring along that diagonal
    # ((dx, dy) -> (-dy, -dx)) gives the same position.
    "diagonal-1": [(0, 0), (1, -1), (1, 1)],
    "diagonal-2": [(0, 0), (1, -1), (1, 0)],
    "diagonal-3": [(0, 0), (1, -1), (0, 2)],
    "diagonal-4": [(0, 0), (1, -1), (2, 0)],
    "diagonal-5": [(0, 0), (1, -1), (0, 1)],
    "diagonal-6": [(0, 0), (1, -1), (-1, 1)],
    "diagonal-7": [(0, 0), (1, -1), (-2, 2)],
    "diagonal-8": [(0, 0), (1, -1), (2, -2)],
    "diagonal-9": [(0, 0), (1, -1), (2, 2)],
    "diagonal-10": [(0, 0), (1, -1), (2, 1)],
    "diagonal-11": [(0, 0), (1, -1), (1, 2)],
    "diagonal-12": [(0, 0), (1, -1), (2, -1)],
    "diagonal-13": [(0, 0), (1, -1), (-1, 2)],
}


def opening_moves(name, size):
    """Turn an opening into actual board coordinates for this board size."""
    center = size // 2 + 1
    return [(center + dx, center + dy) for dx, dy in OPENINGS[name]]
