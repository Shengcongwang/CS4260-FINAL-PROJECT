# CLAUDE.md

Map of the `gomoku/` code for AI assistants and new teammates. Game rules, the
alpha-beta algorithm and the CSV columns are described in README.md.

## Layers

```
  play.py        run_match.py        entry scripts, run from gomoku/ (also run_sweep.py)
    |    \       /        \
    |    agents/        experiments/  agents: interface, baselines, registry, alphabeta/, mcts
    |    |     \              |       experiments: openings, match runner, sweep, rollouts
    |    |   utils/           |       utils: Clock (standard library only; used by agents/mcts.py)
    |    v                    |
    +-> engine/ <-------------+       engine: Gomoku rules, move generation (NumPy only)
```

Dependency rule: `engine/` imports nothing from `agents/`, `experiments/` or `utils/`.
`agents/` imports `engine/` (and may use `utils/`), never `experiments/`. `experiments/`
imports `engine/` only; agents are passed in as objects. The entry scripts wire it together.
`analysis/` reads the results CSVs and imports nothing from `agents/` or `experiments/`;
only `analysis/plots.py` needs matplotlib.

Imports are absolute from the `gomoku/` root (`from engine.game import Gomoku`). Nothing is
installed as a package, so scripts and tests need `gomoku/` on `sys.path`. Every
`__init__.py` is docstring-only: import each symbol from the module that defines it.

## Where things live

| Module | Contents |
| --- | --- |
| `engine/game.py` | `Gomoku` (board, `play`, win/draw, `copy`, `render`), `InvalidMove`, `EMPTY`/`BLACK`/`WHITE`, `DIRECTIONS`, `SUPPORTED_SIZES` |
| `engine/moves.py` | `Move` alias, `nearby_moves` (empty cells within two squares of a stone, center first), `winning_moves` (including gap completions) |
| `agents/base.py` | `Agent` base class, `candidate_moves` |
| `agents/baselines.py` | `RandomAgent`, `GreedyAgent` |
| `agents/registry.py` | `AlphaBeta` and `MCTS` wrappers, `TIME_MARGIN`, `AGENTS` name -> class dict, `make_agent(name)` |
| `agents/alphabeta/search.py` | `AlphaBetaAgent`, `_minimax`, `MOVE_TIME_SECONDS`, `WIN_SCORE`, per-turn transposition table |
| `agents/mcts.py` | `MCTSAgent` (UCT, progressive widening, `ROLLOUT_PLIES` tactical rollouts scored by `evaluate`, one-move proofs) |
| `agents/alphabeta/evaluation.py` | `evaluate`, `RUN_POINTS` (bit-mask scoring of contiguous runs) |
| `agents/alphabeta/tactics.py` | `search_moves` ordering, `symmetric_representatives`, `iter_runs`, `iter_forcing_threes`, `precheck_move` (root), `tactical_scan` (fast bit scan shared by `_minimax` and the MCTS rollouts) |
| `experiments/openings.py` | `OPENINGS` (30 openings as offsets from the center, no two equal under rotation or mirror), `opening_moves` |
| `experiments/match.py` | `play_game`, `play_series` (optional `move_log`), `score`, `save_csv`, `FIELDS`, `MOVE_FIELDS`, `SLACK` |
| `experiments/rollouts.py` | `count_losses` (sampled tactical continuations) |
| `utils/timing.py` | `Clock` per-move timer |
| `experiments/sweep.py` | `run_sweep` (every pair of agents at every size and time limit; writes `games.csv`, `metadata.json`, optional `moves.csv`) |
| `analysis/load.py` | `load_games` (reads `games.csv`, converts numbers and stats JSON) |
| `analysis/metrics.py` | `summarize`, `wilson_interval`, `first_player_score`, `stat_names`, `format_table`, `save_summary` |
| `analysis/plots.py` | `plot_scores`, `plot_stat` (matplotlib, one line per board size) |
| `play.py`, `run_match.py` | Terminal game; batch matches with optional CSV output |
| `run_sweep.py`, `analyze.py` | Full experiment grid into a results folder; table and plots from that folder |
| `run_v2.sh`, `run_v2_more.sh`, `merge_results.py` | Final experiment in 60-game passes (one folder each, finished passes skipped); merge pass folders into one |
| `results/final_v2/all/` | Merged games, per-move log, summary and plots used in the report |

## Conventions

- Coordinates are one-based `(x, y)`: x is the column from the left, y the row from the
  top. `Gomoku.play(x, y)`, agent moves and the CSV `move_list` all use them.
- `game.board` is an `np.int8` array indexed `board[y - 1, x - 1]` (`EMPTY = 0`, `BLACK = 1`,
  `WHITE = -1`); Black moves first. `SUPPORTED_SIZES = (9, 11, 15)`; others raise `ValueError`.
- Five or more in a row wins. `game.result` is from Black's view: `+1` Black won, `-1`
  White won, `0` draw, `None` ongoing. Match rows use the same sign.
- Change the board only through `play()`, which raises `InvalidMove` and leaves the state
  unchanged on a bad move. After the game ends `current_player` stays on the last mover.

## Agent contract

Defined in `agents/base.py`, enforced by `experiments/match.py`:
- `name`: class attribute, written to CSV rows and used by `score()`. `run_match.py`
  appends `-A`/`-B` when both agents have the same name.
- `start_game(seed)`: called once before each game (Black gets `seed`, White `seed + 1`).
  Reset RNGs and per-game state here.
- `choose_move(game, time_limit=None)`: returns one-based `(x, y)`; `game` is a copy, safe to `play()` on.
- `last_stats`: dict of numbers, summed after every move and saved as per-move averages
  (JSON) in `black_stats`/`white_stats`, so refresh it on every move.
- `last_reason`: optional text (default `""`), written only to the per-move log
  (`--moves-out`). Never put text in `last_stats`: `0 + "text"` raises `TypeError`.
- Time: each call is timed with `time.perf_counter()`. Over `time_limit` counts in
  `*_overtime`; over `time_limit + SLACK` (0.05 s) loses by `timeout`. A move `play(*move)`
  rejects (`InvalidMove`/`TypeError`) loses by `illegal move`. `None` means no limit.

## Adding a new agent

1. Create `agents/<name>.py` (or a subpackage like `agents/alphabeta/`) with a subclass of
   `agents.base.Agent`: set `name`, implement `start_game` and `choose_move`. Use
   `candidate_moves(game)` so every agent searches the same move set, and stop early,
   e.g. with `Clock(time_limit * 0.9)` from `utils/timing.py`.
2. Add the class to `AGENTS` in `agents/registry.py`; `run_match.py` takes its
   command-line choices from that dict.
3. Add a test file to `tests/` (flat; copy the `sys.path.insert` header of an existing one).
4. Run the tests, then e.g. `python3 run_match.py <name> greedy --time 0.2 --out results/<file>.csv`.

## Commands (run from `gomoku/`; Python 3.9+ and NumPy)

```
python3 -m unittest discover -s tests       # all tests
python3 play.py [--agent white|black [--time-ms MS]]
python3 run_match.py A B [--size 9|11|15] [--games N] [--time S] [--seed N] [--out F.csv]
                        [--moves-out M.csv] [--quiet]
python3 run_sweep.py --out results/NAME [--agents A B ...] [--sizes 9 15] [--times 0.05 0.2 0.5]
                     [--games N] [--seed N] [--moves] [--quiet]
python3 analyze.py results/NAME [--no-plots]
./run_v2.sh 9|11|15                          # final experiment for one board, resumable
python3 merge_results.py results/final_v2 --out results/final_v2/all
```

## Gotchas

- `AlphaBetaAgent.choose_move(game)` uses the constructor's optional `time_limit`
  in seconds, or the module's `MOVE_TIME_SECONDS` when omitted. The
  registry wrapper sets it on the module (`search.MOVE_TIME_SECONDS = time_limit * TIME_MARGIN`, 0.9; the `MCTS` wrapper applies the same margin);
  a `from ... import` copy would not reach the search. With `time_limit=None` it is left
  unchanged, so it keeps the last value set in the process (5.0 only in a fresh one).
  `play.py` converts the chosen milliseconds to seconds and passes them to the constructor.
- `save_csv` appends and writes the header only for a new file; use a fresh path per run.
- `play_series` plays color-swapped pairs, so an odd `--games` plays one extra game.
- `candidate_moves` (agents/base.py) is `nearby_moves` plus the center on an empty board.
  `AlphaBetaAgent` calls `nearby_moves` and handles the empty board itself. The two are
  kept separate; merging them could change baseline results.
- `agents/alphabeta/tactics.py` imports private helpers (`_move_layout`,
  `_nearby_indexes`, `_five_cell_windows`) from `engine/moves.py`.
- `tactical_scan(position)` returns `(winner, forced_move, blocks)`. `_minimax` calls it at
  every interior node (not at depth-0 leaves, which measured no stronger): a winner returns `+/-WIN_SCORE` without expanding,
  a forced move or block set replaces the move list. `agents/mcts.py` imports it as
  `_rollout_tactics`; alpha-beta must never import from `agents/mcts.py`. The scan reads
  `board.data`, so the board must stay a C-contiguous `int8` array with a true `move_count`.
- `experiments/rollouts.py` is used only by `tests/test_alphabeta.py`. `results/` is not in
  `.gitignore`; the final results are committed on purpose.
- `run_sweep` saves only when a setting finishes, so long settings are split into 60-game
  passes with different seeds. `merge_results.py` refuses to overwrite an existing
  `<out>/games.csv`; delete the old merged folder first.
- MCTS's `simulations` stat counts instant visits to proven nodes, so its average is
  inflated in lost positions; compare medians.
- Keep `tests/` flat. Under `discover -s tests`, a `tests/agents/` package would be
  imported as the top-level name `agents` and collide with the real package.
- Patch names where they are looked up, e.g. `patch("agents.alphabeta.search.perf_counter")`.
- Python 3.9: keep `from __future__ import annotations` in modules with `X | None` or
  `list[...]` annotations; `X | None` outside annotations needs 3.10.
