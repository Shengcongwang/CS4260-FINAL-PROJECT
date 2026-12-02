"""Make the results table and figures from a results folder.

    python analyze.py results/sweep1

Prints the table and writes into the same folder:
    summary.csv                 the table as a CSV
    score_<A>_vs_<B>.png        score of A against B by time limit
    <agent>_<stat>.png          search depth / nodes / simulations by time limit
"""

import argparse
import itertools
import os

from analysis.load import load_games
from analysis.metrics import first_player_score, format_table, save_summary, stat_names, summarize


def main():
    parser = argparse.ArgumentParser(description="Results table and plots from games.csv.")
    parser.add_argument("folder", help="results folder with a games.csv (from run_sweep.py)")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    rows = load_games(args.folder)
    summary = summarize(rows)
    print(f"{len(rows)} games\n")
    print(format_table(summary))

    print("\nBlack's score (first-move advantage):")
    for line in first_player_score(rows):
        time_text = "none" if line["time_limit"] is None else f"{line['time_limit']:g}s"
        print(f"  {line['size']}x{line['size']} {time_text}: {line['black_score']:.2f} "
              f"over {line['games']} games")

    save_summary(summary, os.path.join(args.folder, "summary.csv"))
    print(f"\nsaved {args.folder}/summary.csv")

    if args.no_plots:
        return
    try:
        from analysis.plots import plot_scores, plot_stat
    except ImportError:
        print("matplotlib is not installed, skipping the plots (pip install matplotlib)")
        return

    agents = sorted({s["agent"] for s in summary})
    for a, b in itertools.combinations(agents, 2):
        path = os.path.join(args.folder, f"score_{a}_vs_{b}.png")
        if plot_scores(summary, a, b, path):
            print(f"saved {path}")
    for agent in agents:
        for stat in stat_names(summary):
            path = os.path.join(args.folder, f"{agent}_{stat[5:]}.png")
            if plot_stat(summary, agent, stat, path):
                print(f"saved {path}")


if __name__ == "__main__":
    main()
