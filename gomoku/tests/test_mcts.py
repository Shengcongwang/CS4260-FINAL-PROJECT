"""Tests for MCTS simulations and move selection."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.base import candidate_moves
from agents.mcts import MCTSAgent, _Node, _select_child
from engine.game import BLACK, WHITE, Gomoku
from utils.timing import Clock


def _black_to_move(black_moves, white_moves):
    game = Gomoku(9)
    for black, white in zip(black_moves, white_moves):
        game.play(*black)
        game.play(*white)
    return game


class MCTSTacticalTests(unittest.TestCase):
    def test_immediate_gapped_win_takes_priority_over_the_opponents_win(self):
        game = _black_to_move(
            [(2, 2), (3, 2), (5, 2), (6, 2)],
            [(3, 7), (4, 7), (5, 7), (6, 7)],
        )
        agent = MCTSAgent(simulation_limit=1)

        move = agent.choose_move(game)

        self.assertEqual(move, (4, 2))
        game.play(*move)
        self.assertEqual(game.winner, BLACK)
        self.assertEqual(agent.last_reason, "immediate win")
        self.assertEqual(agent.last_stats["simulations"], 0)

    def test_blocks_opponents_gapped_win_before_creating_open_four(self):
        game = _black_to_move(
            [(3, 5), (4, 5), (5, 5), (9, 9)],
            [(1, 2), (2, 2), (4, 2), (5, 2)],
        )
        agent = MCTSAgent(simulation_limit=1)

        self.assertEqual(agent.choose_move(game), (3, 2))
        self.assertEqual(agent.last_reason, "block alive four")
        self.assertEqual(agent.last_stats["simulations"], 0)

    def test_creates_own_two_ended_four_before_blocking_opponents_three(self):
        game = _black_to_move(
            [(2, 5), (3, 5), (4, 5)],
            [(3, 8), (4, 8), (5, 8)],
        )
        agent = MCTSAgent(simulation_limit=1)

        # Extending at (1, 5) would leave the four with only one open end.
        self.assertEqual(agent.choose_move(game), (5, 5))
        self.assertEqual(agent.last_reason, "create open four")
        self.assertEqual(agent.last_stats["simulations"], 0)

    def test_opponents_three_restricts_search_and_timeout_fallback_to_both_ends(self):
        game = _black_to_move(
            [(9, 1), (9, 3), (8, 9)],
            [(2, 5), (3, 5), (4, 5)],
        )
        agent = MCTSAgent(simulation_limit=2)
        blocks = [(1, 5), (5, 5)]

        with patch.object(agent, "_simulate_once", wraps=agent._simulate_once) as simulate:
            self.assertIn(agent.choose_move(game), blocks)

        root = simulate.call_args.args[1]
        self.assertCountEqual([child.move for child in root.children], blocks)
        self.assertEqual(agent.last_reason, "block alive three (mcts search)")
        self.assertEqual(agent.last_stats["simulations"], 2)

        self.assertIn(agent.choose_move(game, time_limit=0), blocks)
        self.assertEqual(agent.last_reason, "block alive three (random fallback)")
        self.assertEqual(agent.last_stats["simulations"], 0)

    def test_fills_own_gapped_three_to_create_two_ended_four(self):
        game = _black_to_move(
            [(2, 5), (3, 5), (5, 5)],
            [(9, 1), (9, 3), (8, 9)],
        )
        agent = MCTSAgent(simulation_limit=1)

        self.assertEqual(agent.choose_move(game), (4, 5))
        self.assertEqual(agent.last_reason, "create open four")
        self.assertEqual(agent.last_stats["simulations"], 0)

    def test_opponents_gapped_three_leaves_the_gap_and_both_outer_blocks(self):
        game = _black_to_move(
            [(9, 1), (9, 3), (8, 9)],
            [(2, 5), (3, 5), (5, 5)],
        )
        agent = MCTSAgent(simulation_limit=3)
        blocks = [(1, 5), (4, 5), (6, 5)]

        with patch.object(agent, "_simulate_once", wraps=agent._simulate_once) as simulate:
            self.assertIn(agent.choose_move(game), blocks)

        root = simulate.call_args.args[1]
        self.assertCountEqual([child.move for child in root.children], blocks)
        self.assertEqual(agent.last_reason, "block alive three (mcts search)")
        self.assertEqual(agent.last_stats["simulations"], 3)

    def test_gapped_three_at_edge_or_with_blocked_outer_end_does_not_restrict_search(self):
        cases = (
            ([(9, 1), (9, 3), (8, 9)], [(1, 5), (2, 5), (4, 5)]),
            ([(9, 1), (9, 3), (6, 5)], [(2, 5), (3, 5), (5, 5)]),
        )
        for black, white in cases:
            with self.subTest(black=black, white=white):
                game = _black_to_move(black, white)
                agent = MCTSAgent(simulation_limit=1)
                with patch.object(agent, "_simulate_once", wraps=agent._simulate_once) as simulate:
                    self.assertIn(agent.choose_move(game), candidate_moves(game))

                root = simulate.call_args.args[1]
                explored = [child.move for child in root.children]
                self.assertCountEqual(root.untried_moves + explored, candidate_moves(game))
                self.assertEqual(agent.last_reason, "mcts search")


class MCTSTests(unittest.TestCase):
    def test_rollout_keeps_candidates_in_order_as_the_neighborhood_grows(self):
        for size in (9, 11, 15):
            with self.subTest(size=size):
                position = Gomoku(size)
                position.play(1, 1)
                agent = MCTSAgent()
                agent.start_game(42)
                choose = agent.rng.choice
                forced = iter(((3, 3), (5, 5)))
                candidate_counts = []

                def check_candidates(moves):
                    self.assertEqual(list(moves), candidate_moves(position))
                    candidate_counts.append(len(moves))
                    move = next(forced, None)
                    if move is not None:
                        self.assertIn(move, moves)
                        return move
                    return choose(moves)

                with patch.object(agent.rng, "choice", side_effect=check_candidates):
                    result = agent._rollout(position, Clock())

                self.assertTrue(position.game_over)
                self.assertEqual(result, position.result)
                self.assertLess(candidate_counts[0], candidate_counts[1])
                self.assertLess(candidate_counts[1], candidate_counts[2])

    def test_rollout_updates_both_players_from_their_own_perspectives(self):
        game = Gomoku(9)
        for x in range(1, 5):
            game.play(x, 5)
            if x < 4:
                game.play(x, 2)
        before = game.board.tobytes()
        agent = MCTSAgent()
        root = _Node(None, BLACK, [(6, 5)])

        # White expands at (6, 5), then Black completes its row during rollout.
        with patch.object(agent.rng, "choice", return_value=(5, 5)):
            child = agent._simulate_once(game, root, Clock())

        self.assertIsNotNone(child)
        self.assertEqual(root.children, [child])
        self.assertEqual(root.untried_moves, [])
        self.assertEqual(child.move, (6, 5))
        self.assertEqual(child.player_just_moved, WHITE)
        self.assertEqual((root.visits, root.total_score), (1, 1.0))
        self.assertEqual((child.visits, child.total_score), (1, 0.0))
        self.assertEqual(game.board.tobytes(), before)
        self.assertEqual(game.current_player, WHITE)

    def test_draw_gives_both_players_half_a_point(self):
        game = Gomoku(9)
        game.play(5, 5)
        agent = MCTSAgent()
        root = _Node(None, BLACK, [(5, 6)])
        with patch.object(agent, "_rollout", return_value=0):
            child = agent._simulate_once(game, root, Clock())

        self.assertIsNotNone(child)
        self.assertEqual((root.visits, root.total_score), (1, 0.5))
        self.assertEqual((child.visits, child.total_score), (1, 0.5))

    def test_timeout_during_rollout_leaves_root_unchanged(self):
        game = Gomoku(9)
        game.play(5, 5)
        agent = MCTSAgent()
        root = _Node(None, BLACK, [(5, 6)])
        with patch.object(agent, "_rollout", return_value=None) as rollout:
            self.assertIsNone(agent._simulate_once(game, root, Clock()))

        position = rollout.call_args.args[0]
        self.assertIsNot(position, game)
        self.assertEqual(position.last_move, (5, 6))
        self.assertEqual(root.children, [])
        self.assertEqual(root.untried_moves, [(5, 6)])
        self.assertEqual((root.visits, root.total_score), (0, 0.0))

    def test_choose_move_reports_completed_simulations_and_falls_back_on_timeout(self):
        game = Gomoku(9)
        game.play(5, 5)
        agent = MCTSAgent(simulation_limit=1)

        self.assertIn(agent.choose_move(game), candidate_moves(game))
        self.assertEqual(agent.last_stats["simulations"], 1)
        self.assertIn(agent.choose_move(game, time_limit=0), candidate_moves(game))
        self.assertEqual(agent.last_stats["simulations"], 0)
        self.assertEqual(game.move_count, 1)

    def test_uct_explores_a_less_visited_move(self):
        well_tested = _Node((4, 5), WHITE, [], visits=15, total_score=12)
        less_tested = _Node((6, 5), WHITE, [], visits=2, total_score=1)
        root = _Node(None, BLACK, [], children=[well_tested, less_tested], visits=17)

        self.assertIs(_select_child(root), less_tested)

    def test_simulation_follows_uct_on_the_opponents_turn_before_expanding(self):
        game = Gomoku(9)
        game.play(5, 5)
        agent = MCTSAgent()
        # Once White plays (4, 4), Black should prefer (4, 5) from Black's scores.
        black_best = _Node((4, 5), BLACK, [(3, 4)], visits=4, total_score=4)
        black_worst = _Node((6, 5), BLACK, [(7, 5)], visits=4, total_score=0)
        selected_white = _Node((4, 4), WHITE, [], children=[black_worst, black_best], visits=9, total_score=4)
        root = _Node(None, BLACK, [], children=[selected_white], visits=9, total_score=5)

        with patch.object(agent, "_rollout", return_value=BLACK) as rollout:
            child = agent._simulate_once(game, root, Clock())

        self.assertIsNotNone(child)
        self.assertEqual(child.move, (3, 4))
        self.assertEqual(rollout.call_args.args[0].board[4, 3], BLACK)
        self.assertEqual((root.visits, root.total_score), (10, 6))
        self.assertEqual((selected_white.visits, selected_white.total_score), (10, 4))
        self.assertEqual((black_best.visits, black_best.total_score), (5, 5))
        self.assertEqual((black_worst.visits, black_worst.total_score), (4, 0))
        self.assertEqual((child.visits, child.total_score), (1, 0))
        self.assertEqual(game.move_count, 1)

    def test_choose_move_picks_a_most_visited_root_move_and_repeats_with_same_seed(self):
        game = Gomoku(9)
        game.play(5, 5)
        simulations = len(candidate_moves(game)) + 12
        agent = MCTSAgent(simulation_limit=simulations)
        agent.start_game(42)

        with patch.object(agent, "_simulate_once", wraps=agent._simulate_once) as simulate:
            move = agent.choose_move(game)

        root = simulate.call_args.args[1]
        max_visits = max(child.visits for child in root.children)
        self.assertGreater(max_visits, 1)
        self.assertIn(move, [child.move for child in root.children if child.visits == max_visits])
        self.assertEqual(agent.last_stats["simulations"], simulations)
        agent.start_game(42)
        self.assertEqual(agent.choose_move(game), move)
        self.assertEqual(agent.last_stats["simulations"], simulations)


if __name__ == "__main__":
    unittest.main()
