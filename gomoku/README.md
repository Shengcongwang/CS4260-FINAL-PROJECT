# Gomoku

A terminal Gomoku game with two-player mode, alpha-beta and MCTS opponents, and a
reusable Python game engine. Requires Python 3.9+ and NumPy.

## Run

In PowerShell, open the `gomoku` folder inside your `CS4260-FINAL-PROJECT`
checkout, then run:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe play.py
```

If your Python environment already has NumPy, run `python play.py` instead.
Once the environment is set up, only the final command is needed to play again.
To play against an AI, add `--agent white` or `--agent black` to choose its
color. Alpha-beta is the default. Pass `--algorithm mcts` to play against MCTS.
After choosing a board size, enter the AI's time per move in milliseconds.
Press Enter to use the default of 5,000 ms (5 seconds). You can also skip
the time prompt by passing `--time-ms` with a positive whole number.

```powershell
.\.venv\Scripts\python.exe play.py --agent white
.\.venv\Scripts\python.exe play.py --agent white --algorithm mcts
.\.venv\Scripts\python.exe play.py --agent white --algorithm mcts --time-ms 200
```

1. Choose `9`, `11`, or `15`. Dimensions such as `9x9` and `15*15` also work.
2. Empty spots appear as `+`. Black (`X`) moves first, followed by White (`O`).
3. Enter a move such as `3 5` for column 3, row 5. Count from **1**, starting
   at the leftmost column and the top row.
4. After each legal move, the board is displayed. A human player gets a prompt,
   and the agent automatically plays its turn and displays why it chose the move.
   Malformed, out-of-bounds, or occupied coordinates leave both board and turn
   unchanged, and the same player tries again.
5. Five **or more** consecutive stones horizontally, vertically, or along either
   diagonal wins. The final board and winning player are printed. A full board
   without a winner is a draw. Enter `q`, `quit`, or `exit` to stop early.

Players may place a stone on any empty spot. The two-square neighborhood
restriction applies to the agent's search candidates.

## Files

- `play.py`: interactive board-size selection and human or agent turns.
- `run_match.py`: command-line script for running a series of games.
- `run_sweep.py`, `experiments/sweep.py`: run every matchup over a grid of board sizes and time limits.
- `analyze.py`, `analysis/`: results table, confidence intervals and plots from the results CSVs.
- `engine/game.py`: NumPy board, move validation, turn tracking, win/draw checks, and rendering.
- `engine/moves.py`: candidate moves near existing stones and immediate-win detection, including gaps.
- `agents/base.py`: the interface every agent follows, plus `candidate_moves`.
- `agents/baselines.py`: the random and greedy baselines.
- `agents/registry.py`: the alpha-beta and MCTS wrappers and the `AGENTS` dict used by `run_match.py`.
- `agents/alphabeta/search.py`: iterative deepening with alpha-beta pruning and a configurable move budget.
- `agents/alphabeta/evaluation.py`: packed-bit scoring of contiguous stone runs.
- `agents/alphabeta/tactics.py`: search move ordering, symmetry pruning, detection of contiguous threats, and the fast tactics scan shared by alpha-beta and MCTS.
- `experiments/openings.py`: fixed opening positions used in the experiments.
- `experiments/match.py`: plays games between two agents, enforces the time limit, writes results to CSV.
- `experiments/rollouts.py`: standalone helper for experiments with sampled continuations.
- `utils/timing.py`: `Clock`, a per-move timer for agents.
- `tests/`: game-rule, terminal-input, agent and match-runner tests.
- `CLAUDE.md`: a short map of the code, its layers and conventions.

## How the alpha-beta agent plays

On an empty board, the agent plays the center. On later turns, it checks
horizontal, vertical, and diagonal lines in this order:

1. Take an immediate win, including a move that fills a gap to make five.
2. Block an immediate opponent win, including a gap completion.
3. Extend its own three with both ends open if the extension leaves four
   consecutive stones with both ends still open.
4. If the opponent could extend a three the same way, compare the two ends
   as possible blocks using alpha-beta search. If several threes qualify,
   compare the combined set of their blocking squares.

A three only triggers steps 3 and 4 when at least one of its empty ends has
another empty cell beyond it. The edge of the board closes an end.

For step 4 or ordinary play, the agent searches one move ahead, then two, then
three, until its move budget expires or it resolves the position. In interactive
play, the default move budget is five seconds.
Outside step 4 it considers every empty cell within two squares of a stone,
including diagonals. Immediate wins and blocks go first, followed by moves
near promising lines. Alpha-beta pruning can skip replies that cannot change
the result. On timeout the agent uses the best move from the last completed
depth, or its first ranked move if no depth completed.

Every position inside the search, except those at the current depth limit, gets the same checks from a fast bit scan
(`tactical_scan`, also used by the MCTS rollouts). If the side to move can make
five, or can make a four with both ends open while the opponent has no winning
cell, or if the opponent has two winning cells, the position is scored as a win
or loss without searching further. If the opponent has exactly one winning cell,
only that block is searched. If the opponent has a three as in step 4, only its
blocking squares are searched. The first three are proofs; the last is the same
rule of thumb as step 4 and can miss a counterattack with fours.

In ordinary search, if rotating or reflecting the entire board leaves it
identical, the agent searches one representative per group of equivalent first
moves. During a turn, it also caches the scores and search bounds of boards it
has already visited. Different move orders can reach the same board. An entry
at the current depth can save a repeated search, while a best move from a
shallower entry can improve the move order for the next search.

At the end of each search line that reaches the current depth, the agent scores
unfinished boards by counting each maximal contiguous run in all four directions.
It adds the points for its own runs and subtracts the opponent's.
A board edge or an opposing stone closes an end. A terminal win or loss
outweighs any pattern score, and a completed draw scores zero.

| Consecutive stones | Both ends open | One end open | Both ends closed |
| --- | ---: | ---: | ---: |
| Four | 1,000 | 100 | 0 |
| Three | 100 | 10 | 0 |
| Two | 10 | 0 | 0 |

After each decision, `agent.last_depth` gives the deepest completed iteration,
`agent.last_nodes` counts search visits including work before a timeout, and
`agent.last_cache_hits` counts visits that found cached scores or bounds at the
requested depth. These values are zero for direct opening, win, and block
decisions.

## Call the agent from Python

The agent returns an `(x, y)` tuple using one-based coordinates. Use
`game.play(x, y)` to validate and apply it.

```python
from agents.alphabeta.search import AlphaBetaAgent
from engine.game import Gomoku

game = Gomoku(9)
agent = AlphaBetaAgent()
game.play(*agent.choose_move(game))
print(game.render())
```

Useful engine members:

| Member | Meaning |
| --- | --- |
| `board` | NumPy `int8` array: `0` empty, `1` black, `-1` white; indexed `[y-1, x-1]` |
| `current_player` | Player to move; stays at the final mover once the game ends |
| `play(x, y)` | Applies a legal move; raises `InvalidMove` without changing state otherwise |
| `legal_moves()` | All legal `(x, y)` tuples; an empty list after game end |
| `copy()` | Independent game state for simulation |
| `game_over` | True after a win or draw |
| `winner` | `BLACK`, `WHITE`, or `None` |
| `result` | `+1` black win, `-1` white win, `0` draw, `None` ongoing |
| `move_count`, `last_move` | Number of accepted moves and the most recent `(x, y)` |
| `render()` | Board text with coordinate labels |

Use `play()` to make moves; directly editing `board` bypasses turn and result
tracking. Future search algorithms may filter `legal_moves()` themselves.

## Running experiments

All agents go through the same runner so the comparison is fair. To play 20
games of greedy vs random on an 11x11 board with 0.2 s per move:

```
python run_match.py greedy random --size 11 --games 20 --time 0.2 --out results/test.csv
```

Games are played in pairs: each opening from `experiments/openings.py` is played twice
with the two agents swapping colors. A win is 1 point and a draw is 0.5. Each
game is one row in the CSV (who played which color, winner, how the game
ended, number of moves, time per move, the agent's own search stats, and the
full move list).

Add `--moves-out results/moves.csv` to also save one row per move
(`MOVE_FIELDS` in `experiments/match.py`): board size, time limit, the game's
`seed` (to match it with its game row), ply, color, agent, move, time used,
the agent's `last_reason` and that move's `last_stats`. Opening stones and a
forfeited move are not included.

Time limit: the runner times every `choose_move` call. Going over the limit
by more than 0.05 s loses the game (`reason = timeout`), and so does an
illegal move. Moves that go over by less than that are counted in the
`*_overtime` columns. Without `--time` there is no limit.

### Running the full experiment

`run_sweep.py` plays every pair of agents at every board size and time limit
and puts everything in one folder. `analyze.py` turns that folder into the
results table and the figures.

```
python run_sweep.py --agents alphabeta greedy random --sizes 9 15 --times 0.05 0.2 0.5 --games 60 --out results/sweep1
python analyze.py results/sweep1
```

- `--games 60` is one pass over the 30 openings with both colors, per pair per setting.
- The folder gets `games.csv`, `metadata.json` (the grid, code version and machine)
  and `moves.csv` if `--moves` is given. It has to be a new folder each run.
- Games run one at a time on purpose. Running them in parallel would make the
  agents share the CPU and the time limits would no longer mean the same thing.
- `analyze.py` prints one line per (board, time limit, agent, opponent) with wins,
  draws, losses, the score and its 95% confidence interval (Wilson interval, a
  draw counts as half a win), forfeits and the agent's average search stats. It
  saves the same table as `summary.csv`, one `score_A_vs_B.png` per pair and one
  plot per search stat. The plots need matplotlib.

### Adding an agent

Subclass `Agent` from `agents/base.py` and add it to the `AGENTS` dict in
`agents/registry.py`:

```python
import random

from agents.base import Agent, candidate_moves
from utils.timing import Clock

class MyAgent(Agent):
    name = "my-agent"

    def start_game(self, seed):
        self.rng = random.Random(seed)      # reset anything left from the last game

    def choose_move(self, game, time_limit=None):
        clock = Clock(time_limit)
        moves = candidate_moves(game)       # same move set for every agent
        best = moves[0]
        while not clock.expired():
            ...                             # search
        self.last_stats = {"nodes": 1234, "depth": 4}
        return best                         # (x, y), one-based
```

- `game` is a copy, so it is fine to call `game.play()` on it while searching.
- Use `candidate_moves(game)` for the moves to consider (empty cells within
  two squares of a stone) so both agents search the same move set.
- Stop a little before the limit. `Clock(time_limit * 0.9)` is a simple way.
- Put any numbers worth reporting in `self.last_stats`. They get averaged
  over the game and saved in the `black_stats` / `white_stats` columns.
- Optionally set `self.last_reason` to a short text explaining the move. It
  only goes to the per-move log. Keep text out of `last_stats`, which is summed.

`alphabeta` is the agent in `agents/alphabeta/search.py` wrapped in this interface. The
wrapper sets its move budget to 90% of the time limit (5 s if there is no
limit) and reports its search depth, nodes and cache hits.
`mcts` is the agent in `agents/mcts.py`, wrapped the same way so that both
search agents think for the same 90% of the time limit (`TIME_MARGIN` in
`agents/registry.py`).

### The experiment in the report

The report's results are the committed files in `results/final_v2/all/`. Table 1 is the
`alphabeta mcts` rows of `analyze.py`'s table and Figure 1 is `score_alphabeta_vs_mcts.png`.
`analyze.py` overwrites `summary.csv` and the plots, so rebuild them on a copy:

    cp -r results/final_v2/all results/final_v2_check
    python3 analyze.py results/final_v2_check

The games were played from `gomoku/` on one Apple Silicon Mac (macOS, Python 3.11.7), with
the three boards running as three processes at the same time:

1. `./run_v2.sh 9`, `./run_v2.sh 11` and `./run_v2.sh 15`: 16 passes of 60 games per board,
   alpha-beta vs MCTS at 0.2, 1, 2 and 5 s (240 games each) and all four agents at 0.2 s
   (`b<size>_baselines`).
2. `./run_v2_more.sh <size> <round_minutes>` for each board: extra rounds of one pass per time
   limit, until the deadline written in the script (2026-12-02 10:45). This added 1 round on
   9x9, 3 on 11x11 and 4 on 15x15, so the final settings have 300, 420 and 480 games.
3. `python3 merge_results.py results/final_v2 --out results/final_v2/all`
4. `python3 analyze.py results/final_v2/all`

The whole run took about 22 hours. To play the games again, move `results/final_v2` aside
first (`run_v2.sh` skips passes that already exist and `merge_results.py` will not overwrite
`all/games.csv`), and change the deadline in `run_v2_more.sh`, which also needs the macOS
`date` command. Each pass's exact command, seed included, can be rebuilt from its
`metadata.json`. The seeds are fixed, but both agents search for a fixed time per move, so a
rerun gives similar scores, not the same games.

`run_final.sh` and `run_extra.sh` ran the same experiment on the earlier agents, before
alpha-beta used the tactics scan inside its search. Their results (`results/final/`) are not
in the repository.

## Tests

From this folder, after installing NumPy:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

