"""Run the full experiment: every pair of agents at every board size and time limit.

Examples:
    python run_sweep.py --out results/sweep1
    python run_sweep.py --agents alphabeta greedy random --sizes 9 15 --times 0.05 0.2 --games 60 --out results/small

Then make the table and plots with:
    python analyze.py results/sweep1
"""

import argparse

from agents.registry import AGENTS, make_agent
from experiments.sweep import run_sweep


def main():
    parser = argparse.ArgumentParser(description="Run all matchups over a grid of settings.")
    parser.add_argument("--agents", nargs="+", default=sorted(AGENTS), choices=sorted(AGENTS),
                        help="agents to include, every pair plays (default: all)")
    parser.add_argument("--sizes", nargs="+", type=int, default=[9, 15], choices=[9, 11, 15])
    parser.add_argument("--times", nargs="+", type=float, default=[0.05, 0.2, 0.5],
                        help="seconds per move")
    parser.add_argument("--games", type=int, default=60,
                        help="games per pair per setting (60 = each opening with both colors)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="new folder for the results")
    parser.add_argument("--moves", action="store_true", help="also save one row per move")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if len(args.agents) < 2:
        parser.error("need at least two agents")

    pairs = len(args.agents) * (len(args.agents) - 1) // 2
    total = pairs * len(args.sizes) * len(args.times) * args.games
    print(f"{pairs} matchups x {len(args.sizes)} sizes x {len(args.times)} time limits "
          f"x {args.games} games = {total} games")

    rows = run_sweep(make_agent, args.agents, args.sizes, args.times, args.games, args.out,
                     seed=args.seed, save_moves=args.moves, verbose=not args.quiet)
    print(f"saved {len(rows)} games to {args.out}/games.csv")
    print(f"next: python analyze.py {args.out}")


if __name__ == "__main__":
    main()
