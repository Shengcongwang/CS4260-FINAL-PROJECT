"""Tests for MCTS simulations and move selection."""

import sys
import unittest
from pathlib import Path
from random import Random
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.alphabeta.tactics import precheck_move
from agents.base import candidate_moves
from agents.mcts import MCTSAgent, _Node, _rollout_tactics, _select_child
from engine.game import BLACK, WHITE, Gomoku
from engine.moves import winning_moves
from utils.timing import Clock


FORK_STONES = ((4, 6), (5, 6), (7, 6), (6, 4), (6, 5), (6, 7))


def _black_to_move(black_moves, white_moves, *, size=9):
    game = Gomoku(size)
    for black, white in zip(black_moves, white_moves):
        game.play(*black)
        game.play(*white)
    return game


class MCTSTacticalTests(unittest.TestCase):
    def test_rollout_tactics_matches_shared_precheck(self):
        def check(position):
            candidates = candidate_moves(position)
            move, reason, blocks = precheck_move(position, candidates)
            player = position.current_player
            if reason in ("immediate win", "create open four"):
                expected = (player, None, set())
            elif reason == "block alive four":
                wins = winning_moves(position, -player, candidates)
                expected = (-player, None, set()) if len(wins) > 1 else (None, move, set())
            else:
                expected = (None, None, blocks)
            self.assertEqual(_rollout_tactics(position), expected, position.board)

        gapped_three = [(2, 5), (3, 5), (5, 5)]
        gapped_four = [(2, 2), (3, 2), (5, 2), (6, 2)]
        open_four = [(3, 7), (4, 7), (5, 7), (6, 7)]
        fillers = [(9, 1), (9, 3), (8, 9), (9, 9)]
        for black, white in (
            (gapped_three, fillers),
            (fillers, gapped_three),
            (gapped_four, open_four),
            (fillers, gapped_four),
            (fillers, open_four),
        ):
            check(_black_to_move(black, white))

        rng = Random(68257)
        for size in (9, 11, 15):
            for _ in range(16):
                position = Gomoku(size)
                for _ in range(2 * size):
                    position.play(*rng.choice(candidate_moves(position)))
                    if position.game_over:
                        break
                    check(position)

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
        self.assertEqual(agent.last_reason, "block alive three (ranked fallback)")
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

    def test_search_plays_the_fork_that_creates_two_winning_moves(self):
        # White blocks one end of each line, so filling the shared gap does not make an open four.
        white_stones = [(3, 6), (6, 3), (2, 2), (10, 2), (2, 10), (10, 10)]
        game = _black_to_move(FORK_STONES, white_stones, size=11)
        agent = MCTSAgent(simulation_limit=16)
        agent.start_game(42)

        with patch.object(agent, "_simulate_once", wraps=agent._simulate_once) as simulate:
            self.assertEqual(agent.choose_move(game), (6, 6))

        root = simulate.call_args.args[1]
        fork = next(child for child in root.children if child.move == (6, 6))
        self.assertEqual(fork.proven_result, BLACK)
        self.assertEqual(fork.visits, 1)
        self.assertEqual(fork.total_score, fork.visits)
        self.assertEqual(agent.last_stats["simulations"], 1)
        self.assertEqual(agent.last_reason, "proven win (mcts search)")

    def test_search_defends_two_gapped_threes_by_filling_their_shared_gap(self):
        game = _black_to_move(FORK_STONES[:-1], [(2, 2), (10, 2), (2, 10), (10, 10), (8, 9)], size=11)
        game.play(*FORK_STONES[-1])
        agent = MCTSAgent(simulation_limit=16)
        agent.start_game(42)

        with patch.object(agent, "_simulate_once", wraps=agent._simulate_once) as simulate:
            self.assertEqual(agent.choose_move(game), (6, 6))

        root = simulate.call_args.args[1]
        blocks = [(6, 6), (3, 6), (6, 3), (8, 6), (6, 8)]
        self.assertCountEqual([child.move for child in root.children], blocks)
        for child in root.children:
            if child.move != (6, 6):
                self.assertEqual(child.total_score, 0)
        self.assertEqual(agent.last_reason, "block alive three (mcts search)")


class MCTSTests(unittest.TestCase):
    def test_rollout_final_nonwinning_move_matches_engine_draw(self):
        black_moves, white_moves = [], []
        for y in range(9):
            for x in range(9):
                stones = black_moves if (x + 2 * y) % 4 < 2 else white_moves
                stones.append((x + 1, y + 1))
        position = _black_to_move(black_moves, white_moves)
        expected = position.copy()
        expected.play(*black_moves[-1])

        self.assertEqual(MCTSAgent()._rollout(position, Clock()), 0)
        self.assertTrue(position.is_draw)
        self.assertEqual(position.board.tobytes(), expected.board.tobytes())
        self.assertEqual(position.last_move, expected.last_move)
        self.assertEqual(position.move_count, expected.move_count)
        self.assertEqual(position.current_player, expected.current_player)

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

                with (
                    patch("agents.mcts.ROLLOUT_PLIES", 3),
                    patch.object(agent.rng, "choice", side_effect=check_candidates),
                ):
                    result = agent._rollout(position, Clock())

                self.assertFalse(position.game_over)
                self.assertEqual(position.move_count, 4)
                self.assertIsNotNone(result)
                self.assertLess(abs(result), 1)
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

        # White expands at (6, 5), leaving Black an immediate win at (5, 5).
        child = agent._simulate_once(game, root, Clock())

        self.assertIsNotNone(child)
        self.assertEqual(root.children, [child])
        self.assertEqual(root.untried_moves, [])
        self.assertEqual(child.move, (6, 5))
        self.assertEqual(child.player_just_moved, WHITE)
        self.assertEqual((root.visits, root.total_score), (1, 1.0))
        self.assertEqual((child.visits, child.total_score), (1, 0.0))
        self.assertEqual(child.proven_result, BLACK)
        self.assertEqual(game.board.tobytes(), before)
        self.assertEqual(game.current_player, WHITE)

        with patch.object(agent, "_rollout", side_effect=AssertionError("replaying a proven branch")):
            self.assertIs(agent._simulate_once(game, root, Clock()), child)
        self.assertEqual((child.visits, child.total_score), (2, 0.0))

    def test_rollout_win_after_a_random_reply_is_only_a_sample(self):
        game = Gomoku(9)
        game.play(5, 5)
        agent = MCTSAgent()
        root = _Node(None, BLACK, [(5, 6)])

        with patch("agents.mcts._rollout_tactics", side_effect=[(None, None, set()), (WHITE, None, set())]):
            child = agent._simulate_once(game, root, Clock())

        self.assertEqual((child.visits, child.total_score), (1, 1.0))
        self.assertIsNone(child.proven_result)
        self.assertIsNone(root.proven_move)

    def test_draw_and_cutoff_scores_use_both_players_perspectives(self):
        game = Gomoku(9)
        game.play(5, 5)
        agent = MCTSAgent()

        for result, black_score, white_score in ((0, 0.5, 0.5), (0.5, 0.75, 0.25), (-0.5, 0.25, 0.75)):
            with self.subTest(result=result):
                root = _Node(None, BLACK, [(5, 6)])
                with patch.object(agent, "_rollout", return_value=result):
                    child = agent._simulate_once(game, root, Clock())

                self.assertIsNotNone(child)
                self.assertEqual((root.visits, root.total_score), (1, black_score))
                self.assertEqual((child.visits, child.total_score), (1, white_score))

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

    def test_revisiting_a_node_reuses_its_board_without_mutating_it(self):
        game = Gomoku(9)
        game.play(5, 5)
        root = _Node(None, BLACK, [(5, 6)])
        agent = MCTSAgent()

        child = agent._simulate_once(game, root, Clock())
        self.assertIsNone(child.snapshot)
        agent._simulate_once(game, root, Clock())
        snapshot = child.snapshot
        agent._simulate_once(game, root, Clock())

        expected = game.copy()
        expected.play(5, 6)
        self.assertIs(child.snapshot, snapshot)
        self.assertEqual(snapshot.move_count, expected.move_count)
        self.assertEqual(snapshot.last_move, expected.last_move)
        self.assertEqual(snapshot.board.tobytes(), expected.board.tobytes())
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
