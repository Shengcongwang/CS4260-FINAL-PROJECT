"""Play a series of games between two agents from the command line.

Examples:
    python run_match.py greedy random
    python run_match.py greedy random --size 15 --games 40 --time 0.2 --out results/test.csv
    python run_match.py alphabeta greedy --time 0.2 --out results/games.csv --moves-out results/moves.csv
"""

import argparse

from agents.registry import AGENTS, make_agent
from experiments.match import MOVE_FIELDS, play_series, save_csv, score


def main():
    parser = argparse.ArgumentParser(description="Run games between two Gomoku agents.")
    parser.add_argument("agent_a", choices=sorted(AGENTS))
    parser.add_argument("agent_b", choices=sorted(AGENTS))
    parser.add_argument("--size", type=int, default=9, choices=[9, 11, 15])
    parser.add_argument("--games", type=int, default=20, help="total games (even number)")
    parser.add_argument("--time", type=float, default=None, help="seconds per move, default no limit")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="CSV file to append the results to")
    parser.add_argument("--moves-out", default=None, help="CSV file to append one row per move to")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    a = make_agent(args.agent_a)
    b = make_agent(args.agent_b)
    if a.name == b.name:
        # otherwise we can't tell the two apart in the results
        a.name += "-A"
        b.name += "-B"

    moves = [] if args.moves_out else None
    rows = play_series(a, b, args.size, args.time, args.games, args.seed, verbose=not args.quiet,
                       move_log=moves)

    points_a, played = score(rows, a.name)
    points_b, _ = score(rows, b.name)
    draws = sum(row["winner"] == "draw" for row in rows)
    forfeits = sum(row["reason"] in ("timeout", "illegal move") for row in rows)
    print(f"\n{a.name}: {points_a} / {played}    {b.name}: {points_b} / {played}"
          f"    draws: {draws}    forfeits: {forfeits}")

    if args.out:
        save_csv(rows, args.out)
        print(f"saved {len(rows)} games to {args.out}")
    if args.moves_out:
        save_csv(moves, args.moves_out, MOVE_FIELDS)
        print(f"saved {len(moves)} moves to {args.moves_out}")


if __name__ == "__main__":
    main()
