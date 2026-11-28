"""Tests for the agent interface, baselines, openings and match runner."""

import csv
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.base import Agent, candidate_moves
from agents.baselines import GreedyAgent, RandomAgent
from agents.registry import make_agent
from engine.game import BLACK, WHITE, Gomoku
from experiments.match import FIELDS, play_game, play_series, save_csv, score
from experiments.openings import OPENINGS, opening_moves


class CornerAgent(Agent):
    """Always plays (1, 1), which is illegal from the second time on."""
    name = "corner"

    def choose_move(self, game, time_limit=None):
        return (1, 1)


class SlowAgent(RandomAgent):
    name = "slow"

    def choose_move(self, game, time_limit=None):
        time.sleep(0.2)
        return super().choose_move(game, time_limit)


class CheatingAgent(RandomAgent):
    """Tries to change the board it is given."""
    name = "cheater"

    def choose_move(self, game, time_limit=None):
        move = super().choose_move(game, time_limit)
        game.board[:] = game.current_player
        return move


class OpeningTests(unittest.TestCase):
    def test_openings_are_legal_on_every_size(self):
        for size in (9, 11, 15):
            for name in OPENINGS:
                game = Gomoku(size)
                for move in opening_moves(name, size):
                    game.play(*move)
                self.assertFalse(game.game_over)

    def test_center_opening(self):
        self.assertEqual(opening_moves("center", 9), [(5, 5)])
        self.assertEqual(opening_moves("center", 15), [(8, 8)])


class AgentTests(unittest.TestCase):
    def test_candidates_on_empty_board(self):
        self.assertEqual(candidate_moves(Gomoku(11)), [(6, 6)])

    def test_candidates_stay_near_stones(self):
        game = Gomoku(15)
        game.play(8, 8)
        moves = candidate_moves(game)
        self.assertEqual(len(moves), 24)
        for x, y in moves:
            self.assertTrue(abs(x - 8) <= 2 and abs(y - 8) <= 2)

    def test_greedy_takes_the_win(self):
        game = Gomoku(9)
        # Black: (1..4, 1), White: (1..4, 9), Black to move
        for x in range(1, 5):
            game.play(x, 1)
            game.play(x, 9)
        agent = GreedyAgent()
        agent.start_game(0)
        self.assertEqual(agent.choose_move(game), (5, 1))

    def test_greedy_blocks(self):
        game = Gomoku(9)
        for x in range(1, 5):
            game.play(x, 1)
            if x < 4:
                game.play(x, 9)
        # White has three on the bottom row, Black has four on top: must block
        self.assertEqual(game.current_player, WHITE)
        agent = GreedyAgent()
        agent.start_game(0)
        self.assertEqual(agent.choose_move(game), (5, 1))

    def test_unknown_agent(self):
        with self.assertRaises(ValueError):
            make_agent("nope")


class MatchTests(unittest.TestCase):
    def test_random_game_finishes(self):
        row = play_game(RandomAgent(), RandomAgent(), size=9, seed=3)
        self.assertEqual(set(row), set(FIELDS))
        self.assertIn(row["reason"], ("five", "draw"))
        self.assertEqual(len(row["move_list"].split()), row["moves"])

    def test_same_seed_same_game(self):
        first = play_game(RandomAgent(), GreedyAgent(), seed=7, opening="direct")
        second = play_game(RandomAgent(), GreedyAgent(), seed=7, opening="direct")
        self.assertEqual(first["move_list"], second["move_list"])

    def test_opening_is_played_first(self):
        row = play_game(RandomAgent(), RandomAgent(), size=11, opening="diagonal")
        self.assertTrue(row["move_list"].startswith("6,6 7,5"))

    def test_illegal_move_loses(self):
        row = play_game(RandomAgent(), CornerAgent(), size=9, opening="center")
        # White plays (1, 1) once legally, then repeats it
        self.assertEqual(row["reason"], "illegal move")
        self.assertEqual(row["winner"], "black")
        self.assertEqual(row["result"], BLACK)

    def test_timeout_loses(self):
        row = play_game(SlowAgent(), RandomAgent(), time_limit=0.05)
        self.assertEqual(row["reason"], "timeout")
        self.assertEqual(row["winner"], "white")
        self.assertEqual(row["black_overtime"], 1)

    def test_no_limit_means_no_timeout(self):
        row = play_game(SlowAgent(), CornerAgent(), time_limit=None)
        self.assertEqual(row["reason"], "illegal move")

    def test_agent_cannot_change_the_real_board(self):
        row = play_game(CheatingAgent(), RandomAgent(), seed=1)
        self.assertIn(row["reason"], ("five", "draw"))

    def test_stats_are_averaged(self):
        class Counting(RandomAgent):
            name = "counting"

            def choose_move(self, game, time_limit=None):
                self.last_stats = {"nodes": 10}
                return super().choose_move(game, time_limit)

        row = play_game(Counting(), RandomAgent(), seed=2)
        self.assertEqual(row["black_stats"], '{"nodes": 10.0}')
        self.assertEqual(row["white_stats"], "{}")

    def test_series_swaps_colors(self):
        a, b = GreedyAgent(), RandomAgent()
        rows = play_series(a, b, size=9, games=6)
        self.assertEqual(len(rows), 6)
        for first, second in zip(rows[::2], rows[1::2]):
            self.assertEqual(first["opening"], second["opening"])
            self.assertEqual((first["black"], first["white"]), ("greedy", "random"))
            self.assertEqual((second["black"], second["white"]), ("random", "greedy"))

    def test_greedy_beats_random(self):
        rows = play_series(GreedyAgent(), RandomAgent(), size=9, games=40)
        greedy, played = score(rows, "greedy")
        rand, _ = score(rows, "random")
        self.assertEqual(played, 40)
        self.assertEqual(greedy + rand, 40)
        self.assertGreater(greedy, 30)

    def test_csv(self):
        rows = play_series(GreedyAgent(), RandomAgent(), games=2)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "out", "results.csv")
            save_csv(rows, path)
            save_csv(rows, path)
            with open(path, newline="") as f:
                saved = list(csv.DictReader(f))
        self.assertEqual(len(saved), 4)
        self.assertEqual(saved[0]["black"], "greedy")
        self.assertEqual(list(saved[0]), FIELDS)


if __name__ == "__main__":
    unittest.main()
