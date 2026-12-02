"""Put the games from several result folders into one folder for analyze.py.

Example (the final experiment is saved as one folder per pass):
    python merge_results.py results/final --out results/final/all
    python analyze.py results/final/all

Every sub-folder of the first argument that has a games.csv is included.
moves.csv files are merged the same way when they exist.
"""

import argparse
import csv
import os


def merge(folders, name, out_dir):
    """Write all rows of `name` from the folders into out_dir. Returns the row count."""
    rows, fields = [], None
    for folder in folders:
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            continue
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if fields is None:
                fields = reader.fieldnames
            elif reader.fieldnames != fields:
                raise ValueError(f"{path} has different columns")
            rows.extend(reader)
    if rows:
        with open(os.path.join(out_dir, name), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description="Merge result folders into one.")
    parser.add_argument("parent", help="folder that contains the result folders")
    parser.add_argument("--out", required=True, help="new folder for the merged files")
    args = parser.parse_args()

    out = os.path.abspath(args.out)
    folders = sorted(
        os.path.join(args.parent, name) for name in os.listdir(args.parent)
        if os.path.exists(os.path.join(args.parent, name, "games.csv"))
        and os.path.abspath(os.path.join(args.parent, name)) != out)
    if os.path.exists(os.path.join(out, "games.csv")):
        parser.error(f"{out}/games.csv already exists, pick a new --out folder")
    os.makedirs(out, exist_ok=True)
    games = merge(folders, "games.csv", out)
    moves = merge(folders, "moves.csv", out)
    print(f"merged {len(folders)} folders: {games} games, {moves} moves -> {args.out}")


if __name__ == "__main__":
    main()
