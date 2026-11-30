"""Tests for the experiment sweep and the analysis of its results."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.registry import make_agent
from analysis.load import load_games
from analysis.metrics import (first_player_score, format_table, save_summary, stat_names,
                              summarize, wilson_interval)
from experiments.sweep import run_sweep


def game(black, white, winner, size=9, time_limit=0.1, reason="five", black_stats=None):
    """A game row like load_games returns, with only the fields the metrics use."""
    return {
        "size": size, "time_limit": time_limit, "black": black, "white": white,
        "winner": winner, "reason": reason, "moves": 20,
        "black_avg_time": 0.05, "white_avg_time": 0.01,
        "black_max_time": 0.09, "white_max_time": 0.02,
        "black_stats": black_stats or {}, "white_stats": {},
    }


class WilsonTests(unittest.TestCase):
    def test_all_wins_still_has_width(self):
        low, high = wilson_interval(10, 10)
        self.assertEqual(high, 1.0)
        self.assertTrue(0.6 < low < 0.8)

    def test_half(self):
        low, high = wilson_interval(50, 100)
        self.assertAlmostEqual(low, 0.4038, places=3)
        self.assertAlmostEqual(high, 0.5962, places=3)

    def test_more_games_is_narrower(self):
        small = wilson_interval(6, 10)
        large = wilson_interval(60, 100)
        self.assertGreater(small[1] - small[0], large[1] - large[0])

    def test_no_games(self):
        self.assertEqual(wilson_interval(0, 0), (0.0, 1.0))


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            game("a", "b", "black", black_stats={"depth": 2}),
            game("b", "a", "white"),
            game("a", "b", "draw", black_stats={"depth": 4}),
            game("b", "a", "black", reason="timeout"),
        ]
        self.summary = summarize(self.rows)

    def line(self, agent):
        return next(s for s in self.summary if s["agent"] == agent)

    def test_one_line_per_side(self):
        self.assertEqual([(s["agent"], s["opponent"]) for s in self.summary],
                         [("a", "b"), ("b", "a")])

    def test_counts_and_score(self):
        a = self.line("a")
        self.assertEqual((a["games"], a["wins"], a["draws"], a["losses"]), (4, 2, 1, 1))
        self.assertEqual(a["score"], 0.625)
        self.assertTrue(a["ci_low"] < 0.625 < a["ci_high"])

    def test_two_sides_add_up(self):
        self.assertEqual(self.line("a")["score"] + self.line("b")["score"], 1.0)

    def test_forfeit_goes_to_the_loser(self):
        # a was White in the game that ended by timeout and Black won
        self.assertEqual(self.line("a")["forfeits"], 1)
        self.assertEqual(self.line("b")["forfeits"], 0)

    def test_stats_are_averaged(self):
        self.assertEqual(self.line("a")["stat_depth"], 3.0)
        self.assertNotIn("stat_depth", self.line("b"))
        self.assertEqual(stat_names(self.summary), ["stat_depth"])

    def test_settings_are_kept_apart(self):
        rows = self.rows + [game("a", "b", "black", size=15)]
        self.assertEqual(len(summarize(rows)), 4)

    def test_first_player_score(self):
        black = first_player_score(self.rows)
        self.assertEqual(black, [{"size": 9, "time_limit": 0.1, "games": 4, "black_score": 0.625}])

    def test_table_and_csv(self):
        text = format_table(self.summary)
        self.assertIn("depth=3", text)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "summary.csv")
            save_summary(self.summary, path)
            with open(path) as f:
                header = f.readline().strip().split(",")
        self.assertEqual(header[:4], ["size", "time_limit", "agent", "opponent"])
        self.assertEqual(header[-1], "stat_depth")


class SweepTests(unittest.TestCase):
    def test_small_sweep(self):
        with tempfile.TemporaryDirectory() as folder:
            out = os.path.join(folder, "run")
            rows = run_sweep(make_agent, ["greedy", "random"], [9, 11], [0.5], 4, out,
                             save_moves=True, verbose=False)
            self.assertEqual(len(rows), 8)

            loaded = load_games(out)
            self.assertEqual(len(loaded), 8)
            self.assertEqual({row["size"] for row in loaded}, {9, 11})
            self.assertEqual(loaded[0]["time_limit"], 0.5)
            self.assertIsInstance(loaded[0]["black_stats"], dict)
            self.assertTrue(os.path.exists(os.path.join(out, "moves.csv")))

            with open(os.path.join(out, "metadata.json")) as f:
                metadata = json.load(f)
            self.assertEqual(metadata["agents"], ["greedy", "random"])
            self.assertEqual(metadata["total_games"], 8)

            summary = summarize(loaded)
            greedy = next(s for s in summary if s["agent"] == "greedy" and s["size"] == 9)
            self.assertEqual(greedy["games"], 4)

            # the same folder cannot be used twice
            with self.assertRaises(ValueError):
                run_sweep(make_agent, ["greedy", "random"], [9], [0.5], 2, out, verbose=False)

    def test_settings_get_different_seeds(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = run_sweep(make_agent, ["greedy", "random"], [9], [0.5, 1.0], 2,
                             os.path.join(folder, "run"), verbose=False)
        self.assertEqual(len({row["seed"] for row in rows}), 4)

    def test_plots(self):
        try:
            from analysis.plots import plot_scores, plot_stat
        except ImportError:
            self.skipTest("matplotlib not installed")
        rows = [game("a", "b", "black", size=size, time_limit=limit, black_stats={"depth": 2})
                for size in (9, 15) for limit in (0.1, 0.5)]
        summary = summarize(rows)
        with tempfile.TemporaryDirectory() as folder:
            score_path = os.path.join(folder, "score.png")
            stat_path = os.path.join(folder, "depth.png")
            self.assertTrue(plot_scores(summary, "a", "b", score_path))
            self.assertTrue(plot_stat(summary, "a", "stat_depth", stat_path))
            self.assertGreater(os.path.getsize(score_path), 1000)
            self.assertGreater(os.path.getsize(stat_path), 1000)
            self.assertFalse(plot_scores(summary, "a", "nobody", score_path))
            self.assertFalse(plot_stat(summary, "b", "stat_depth", stat_path))


if __name__ == "__main__":
    unittest.main()
