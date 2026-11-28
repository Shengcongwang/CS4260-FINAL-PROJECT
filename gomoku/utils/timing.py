"""Per-move timer for agents (split out of agents.py).

Standard library only. No built-in agent uses it; it is the timer shown in
the README's "Adding an agent" template.
"""

from __future__ import annotations

import time


class Clock:
    """Per-move timer. Create one at the top of choose_move and poll expired()."""

    def __init__(self, time_limit=None):
        self.time_limit = time_limit
        self.start = time.perf_counter()

    def elapsed(self):
        return time.perf_counter() - self.start

    def expired(self):
        # time_limit=None means no limit
        return self.time_limit is not None and self.elapsed() >= self.time_limit
