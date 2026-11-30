"""Threat definitions and search behavior for the alpha-beta player."""

import sys
import unittest
from math import inf
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.alphabeta.evaluation import RUN_POINTS
from agents.alphabeta.search import WIN_SCORE, AlphaBetaAgent, _SearchBudget, _SearchTimeout, _evaluate, _minimax
from agents.alphabeta.tactics import iter_forcing_threes, iter_runs, search_moves, symmetric_representatives
from engine.game import BLACK, WHITE, Gomoku
from engine.moves import _winning_cells, nearby_moves, winning_moves
from experiments.rollouts import count_losses


FILLERS = [(x, y) for y in (1, 3, 5, 7, 9, 11) for x in (9, 11)]


def black_to_move(white_moves, black_moves=None):
    """Reach a Black turn through legal moves, with isolated Black fillers by default."""
    game = Gomoku(11)
    if black_moves is None:
        black_moves = FILLERS[:len(white_moves)]
    for black_move, white_move in zip(black_moves, white_moves):
        game.play(*black_move)
        game.play(*white_move)
    assert game.current_player == BLACK and not game.game_over
    return game


class ThreatTests(unittest.TestCase):
    def test_open_four_with_one_end_at_the_edge_in_every_direction(self):
        cases = [
            ([(1, 4), (2, 4), (3, 4), (4, 4)], (5, 4)),
            ([(4, 1), (4, 2), (4, 3), (4, 4)], (4, 5)),
            ([(1, 1), (2, 2), (3, 3), (4, 4)], (5, 5)),
            ([(1, 11), (2, 10), (3, 9), (4, 8)], (5, 7)),
        ]
        for stones, block in cases:
            with self.subTest(stones=stones):
                self.assertEqual(winning_moves(black_to_move(stones), WHITE), [block])

    def test_open_four_with_one_end_occupied_by_defender(self):
        game = black_to_move(
            [(2, 4), (3, 4), (4, 4), (5, 4)],
            [(1, 4), *FILLERS[:3]],
        )
        self.assertEqual(winning_moves(game, WHITE), [(6, 4)])

    def test_forcing_three_reports_both_blocks_and_only_valid_extensions(self):
        # After extending at (1, 5), the four would touch the edge. The other
        # extension makes four with both ends open.
        game = black_to_move([(2, 5), (3, 5), (4, 5)])
        self.assertEqual(
            list(iter_forcing_threes(game.board.tolist(), WHITE)),
            [(((1, 5), (5, 5)), ((5, 5),))],
        )

    def test_forcing_three_requires_space_beyond_at_least_one_open_end(self):
        game = black_to_move(
            [(2, 5), (3, 5), (4, 5)], [(6, 5), *FILLERS[:2]]
        )
        self.assertEqual(list(iter_forcing_threes(game.board.tolist(), WHITE)), [])

    def test_forcing_three_on_a_diagonal_with_one_open_end_is_ignored(self):
        stones = [(3, 7), (4, 6), (5, 5)]
        blocked = black_to_move(stones, [(2, 8), *FILLERS[:2]])
        unblocked = black_to_move(stones)
        self.assertEqual(list(iter_forcing_threes(blocked.board.tolist(), WHITE)), [])
        self.assertEqual(
            list(iter_forcing_threes(unblocked.board.tolist(), WHITE)),
            [(((2, 8), (6, 4)), ((2, 8), (6, 4)))],
        )

    def test_both_gapped_three_shapes_report_gap_and_outer_ends_in_every_direction(self):
        directions = ((1, 0), (0, 1), (1, 1), (1, -1))
        for dx, dy in directions:
            start_y = 8 if dy < 0 else 3
            line = [(3 + i * dx, start_y + i * dy) for i in range(6)]
            for gap_index in (2, 3):
                with self.subTest(direction=(dx, dy), gap_index=gap_index):
                    stones = [line[i] for i in range(1, 5) if i != gap_index]
                    game = black_to_move(stones)
                    [(blocks, extensions)] = list(iter_forcing_threes(game.board.tolist(), WHITE))
                    self.assertEqual(blocks, (line[0], line[gap_index], line[5]))
                    self.assertEqual(extensions, (line[gap_index],))

    def test_gapped_three_cannot_force_an_open_four_with_an_obstructed_outer_end(self):
        stones = [(3, 5), (4, 5), (6, 5)]
        for blockers in ([(2, 5)], [(7, 5)], [(2, 5), (7, 5)]):
            with self.subTest(blockers=blockers):
                game = black_to_move(stones, blockers + FILLERS[:3 - len(blockers)])
                self.assertEqual(list(iter_forcing_threes(game.board.tolist(), WHITE)), [])
        edge = black_to_move([(1, 5), (2, 5), (4, 5)])
        self.assertEqual(list(iter_forcing_threes(edge.board.tolist(), WHITE)), [])


class AlphaBetaTests(unittest.TestCase):
    def test_fast_evaluation_matches_run_scanner_on_all_board_sizes(self):
        random = Random(4260)
        for size in (9, 11, 15):
            game = Gomoku(size)
            for _ in range(35):
                game.play(*random.choice(game.legal_moves()))
                board = game.board.tolist()
                expected = sum(
                    color * RUN_POINTS.get((length, len(open_ends)), 0)
                    for color in (BLACK, WHITE)
                    for length, open_ends in iter_runs(board, color)
                )
                self.assertEqual(_evaluate(game, BLACK), expected)
                self.assertEqual(_evaluate(game, WHITE), -expected)
                if game.game_over:
                    break

    def test_evaluator_weights_maximal_runs_by_open_ends(self):
        cases = (
            ([(4, 4), (5, 5), (6, 6), (7, 7)], [], 1_000),
            ([(4, 5), (5, 5), (6, 5), (7, 5)], [(3, 5)], 100),
            ([(4, 5), (5, 5), (6, 5)], [], 100),
            ([(1, 5), (2, 5), (3, 5)], [], 10),
            ([(4, 5), (5, 5)], [], 10),
            ([(4, 5), (5, 5), (6, 5), (7, 5)], [(3, 5), (8, 5)], 0),
        )
        for stones, blockers, expected in cases:
            with self.subTest(stones=stones, blockers=blockers):
                white_stones = blockers + FILLERS[:len(stones) - len(blockers)]
                game = black_to_move(white_stones, stones)
                self.assertEqual(_evaluate(game, BLACK), expected)
                self.assertEqual(_evaluate(game, WHITE), -expected)

    def test_search_counts_a_win_on_the_tenth_move(self):
        game = Gomoku(9)
        game.play(5, 5)
        game.play(3, 3)  # White's root candidate counts as the first move.
        continuation = (
            (2, 4), (5, 3), (3, 4), (7, 3), (4, 4),
            (7, 5), (5, 4), (7, 7), (6, 4),
        )

        def only_move(position):
            return [continuation[position.move_count - game.move_count]]

        with patch("agents.alphabeta.search.search_moves", side_effect=only_move):
            # The final stone wins. One fewer turn leaves a threatening board
            # that receives a heuristic score instead of a terminal loss.
            budget = _SearchBudget(inf)
            self.assertEqual(_minimax(game, 8, -inf, inf, WHITE, budget), -1_000)
            self.assertEqual(_minimax(game, 9, -inf, inf, WHITE, budget), -WIN_SCORE)

    def test_alpha_beta_matches_plain_minimax_and_visits_fewer_nodes(self):
        game = Gomoku(9)
        game.play(5, 5)
        game.play(5, 4)
        plain_nodes = 0

        def plain_minimax(position, depth):
            nonlocal plain_nodes
            plain_nodes += 1
            if position.result is not None:
                return position.result * WIN_SCORE
            if depth == 0:
                return _evaluate(position, BLACK)
            scores = []
            for move in nearby_moves(position):
                child = position.copy()
                child.play(*move)
                scores.append(plain_minimax(child, depth - 1))
            return max(scores) if position.current_player == BLACK else min(scores)

        budget = _SearchBudget(inf)
        self.assertEqual(_minimax(game, 2, -inf, inf, BLACK, budget), plain_minimax(game, 2))
        self.assertLess(budget.nodes, plain_nodes)

    def test_cached_bounds_preserve_full_window_score(self):
        game = Gomoku(9)
        game.play(5, 5)
        game.play(5, 4)
        expected = _minimax(game, 3, -inf, inf, BLACK, _SearchBudget(inf))
        windows = ((expected + 1, inf), (-inf, expected - 1))
        for alpha, beta in windows:
            with self.subTest(alpha=alpha, beta=beta):
                budget = _SearchBudget(inf)
                _minimax(game, 3, alpha, beta, BLACK, budget)
                hits_before = budget.cache_hits
                self.assertEqual(_minimax(game, 3, -inf, inf, BLACK, budget), expected)
                self.assertGreater(budget.cache_hits, hits_before)

    def test_search_reuses_a_board_reached_in_a_different_move_order(self):
        first, second = Gomoku(9), Gomoku(9)
        for move in ((5, 5), (3, 5), (4, 5), (5, 4), (4, 6)):
            first.play(*move)
        for move in ((5, 5), (5, 4), (4, 6), (3, 5), (4, 5)):
            second.play(*move)
        budget = _SearchBudget(inf)
        score = _minimax(first, 2, -inf, inf, WHITE, budget)
        before = budget.nodes
        self.assertEqual(_minimax(second, 2, -inf, inf, WHITE, budget), score)
        self.assertEqual(budget.nodes, before + 1)

        budget.deadline = 0
        with self.assertRaises(_SearchTimeout):
            _minimax(second, 2, -inf, inf, WHITE, budget)

    def test_move_order_prioritizes_wins_and_blocks_without_dropping_moves(self):
        game = black_to_move([(1, 8), (2, 8), (3, 8), (4, 8)], [(1, 2), (2, 2), (3, 2), (4, 2)])
        ordered = search_moves(game)
        self.assertCountEqual(ordered, nearby_moves(game))
        self.assertEqual(ordered[:2], [(5, 2), (5, 8)])

    def test_root_only_groups_moves_when_the_board_has_the_same_symmetry(self):
        game = Gomoku(9)
        game.play(5, 5)
        moves = [(5, 4), (6, 5), (6, 6)]
        self.assertEqual(symmetric_representatives(game, moves), [(5, 4), (6, 6)])

        game.play(7, 6)
        self.assertEqual(symmetric_representatives(game, moves), moves)

    def test_agent_searches_past_ten_and_ignores_an_iteration_finished_after_the_deadline(self):
        game = Gomoku(9)
        game.play(5, 5)
        first, second = (5, 4), (6, 6)
        now = 0.0
        agent = AlphaBetaAgent()

        def score_candidate(position, depth, alpha, beta, player, budget):
            nonlocal now
            if depth == 11:  # The root candidate makes this a 12-move iteration.
                if position.last_move == first:
                    now = 5.0
                    return 20
                return 0
            return 10 if position.last_move == second else 0

        with (
            patch("agents.alphabeta.search.search_moves", return_value=[first, second]),
            patch("agents.alphabeta.search.perf_counter", side_effect=lambda: now),
            patch("agents.alphabeta.search._minimax", side_effect=score_candidate),
        ):
            self.assertEqual(agent.choose_move(game), second)
        self.assertEqual(agent.last_depth, 11)

    def test_agent_returns_a_legal_fallback_when_no_depth_finishes(self):
        game = Gomoku(9)
        game.play(5, 5)
        agent = AlphaBetaAgent()
        with patch("agents.alphabeta.search.perf_counter", side_effect=[0.0, 5.0]):
            self.assertIn(agent.choose_move(game), game.legal_moves())
        self.assertEqual(agent.last_depth, 0)

    def test_sampled_losses_count_only_wins_within_the_horizon(self):
        game = black_to_move(FILLERS[:4], [(1, 4), (2, 4), (3, 4), (4, 4)])
        self.assertEqual(count_losses(game, WHITE, 0, samples=4, seed=0), 0)
        self.assertEqual(count_losses(game, WHITE, 1, samples=4, seed=0), 4)
        self.assertEqual(game.move_count, 8)
        self.assertFalse(game.game_over)

    def test_agent_takes_its_own_win_before_blocking(self):
        black_stones = [(2, 2), (3, 2), (4, 2), (5, 2)]
        for final_white_stone, threat in (((9, 9), "forcing three"), ((6, 7), "alive four")):
            with self.subTest(threat=threat):
                game = black_to_move([(3, 7), (4, 7), (5, 7), final_white_stone], black_stones)
                agent = AlphaBetaAgent()

                game.play(*agent.choose_move(game))

                self.assertEqual(game.winner, BLACK)
                self.assertEqual(agent.last_reason, "immediate win")

    def test_white_completes_a_gapped_win_without_checking_defense_or_search(self):
        game = Gomoku(9)
        for black, white in zip(((2, 2), (3, 2), (4, 2), (5, 2)), ((2, 7), (3, 7), (5, 7), (6, 7))):
            game.play(*black)
            game.play(*white)
        game.play(9, 9)
        agent = AlphaBetaAgent()

        with (
            patch("agents.alphabeta.tactics._winning_cells", wraps=_winning_cells) as scan,
            patch("agents.alphabeta.tactics._forcing_three_moves", side_effect=AssertionError("three check ran")),
            patch("agents.alphabeta.search._minimax", side_effect=AssertionError("search ran")),
        ):
            move = agent.choose_move(game)

        scan.assert_called_once()
        self.assertEqual(scan.call_args.args[-1], WHITE)
        self.assertEqual(move, (4, 7))
        game.play(*move)
        self.assertEqual(game.winner, WHITE)
        self.assertEqual(agent.last_reason, "immediate win")

    def test_agent_blocks_immediate_win_before_other_threats(self):
        game = black_to_move(
            [(1, 3), (2, 3), (3, 3), (4, 3)],
            [(2, 8), (3, 8), (4, 8), FILLERS[0]],  # Black can make a two-ended four.
        )
        agent = AlphaBetaAgent()
        self.assertEqual(agent.choose_move(game), (5, 3))
        self.assertEqual(agent.last_reason, "block alive four")

    def test_agent_blocks_gapped_five_or_six_ahead_of_alive_three(self):
        gapped_four = [(1, 4), (2, 4), (4, 4), (5, 4)]
        alive_three = [(5, 8), (6, 8), (7, 8)]
        for extra in ([], [(6, 4)]):
            with self.subTest(overline=bool(extra)):
                game = black_to_move(gapped_four + extra + alive_three)
                agent = AlphaBetaAgent()
                self.assertEqual(agent.choose_move(game), (3, 4))
                self.assertEqual(agent.last_reason, "block alive four")

    def test_agent_creates_its_own_two_ended_four_before_blocking_a_three(self):
        game = black_to_move([(3, 8), (4, 8), (5, 8)], [(2, 5), (3, 5), (4, 5)])
        agent = AlphaBetaAgent()
        self.assertEqual(agent.choose_move(game), (5, 5))
        self.assertEqual(agent.last_reason, "create open four")
        self.assertEqual(agent.last_nodes, 0)

    def test_agent_fills_its_own_gapped_three_before_blocking_a_three(self):
        game = black_to_move([(3, 8), (4, 8), (5, 8)], [(3, 5), (4, 5), (6, 5)])
        agent = AlphaBetaAgent()

        move = agent.choose_move(game)

        self.assertEqual(move, (5, 5))
        self.assertEqual(agent.last_reason, "create open four")
        self.assertEqual(agent.last_nodes, 0)
        game.play(*move)
        self.assertCountEqual(winning_moves(game, BLACK), [(2, 5), (7, 5)])

    def test_agent_searches_both_ends_and_chooses_the_better_block(self):
        game = black_to_move([(3, 5), (4, 5), (5, 5)], [(2, 4), (2, 6), FILLERS[0]])
        agent = AlphaBetaAgent()
        checked = []
        now = 0.0

        def evaluate_first_iteration(position, depth, alpha, beta, player, budget):
            nonlocal now
            if depth == 0:
                checked.append(position.last_move)
            else:
                now = budget.deadline
            return _minimax(position, depth, alpha, beta, player, budget)

        with (
            patch("agents.alphabeta.search.perf_counter", side_effect=lambda: now),
            patch("agents.alphabeta.search._minimax", side_effect=evaluate_first_iteration),
        ):
            # (2, 5) blocks White and forms an alive three for Black.
            self.assertEqual(agent.choose_move(game), (2, 5))
        self.assertCountEqual(checked, [(2, 5), (6, 5)])
        self.assertEqual(agent.last_reason, "block alive three (alpha-beta search)")

    def test_agent_searches_the_gap_and_both_outer_ends_of_opponent_gapped_three(self):
        game = black_to_move([(3, 5), (4, 5), (6, 5)], [(5, 4), (5, 6), FILLERS[0]])
        agent = AlphaBetaAgent()
        checked = []
        now = 0.0

        def evaluate_first_iteration(position, depth, alpha, beta, player, budget):
            nonlocal now
            if depth == 0:
                checked.append(position.last_move)
            else:
                now = budget.deadline
            return _minimax(position, depth, alpha, beta, player, budget)

        with (
            patch("agents.alphabeta.search.perf_counter", side_effect=lambda: now),
            patch("agents.alphabeta.search._minimax", side_effect=evaluate_first_iteration),
        ):
            # The gap also makes a vertical alive three for Black.
            self.assertEqual(agent.choose_move(game), (5, 5))
        self.assertCountEqual(checked, [(2, 5), (5, 5), (7, 5)])
        self.assertEqual(agent.last_reason, "block alive three (alpha-beta search)")

    def test_search_finds_the_only_winning_move_five_plies_ahead(self):
        # This endgame has nine empty cells and no direct block or win. Only
        # (5, 9) leads to a forced Black win, on the fifth ply. Every other
        # first move lets White force a draw or win.
        rows = (
            "OXOXXXOOX",
            "OXXXOOXOX",
            "XXOOXXOOX",
            "OOXOOOXXO",
            "XOOOXXOOX",
            "XOO...XXO",
            "XXO.X.OOX",
            "OOXO.O.XO",
            "OXOX.X.XX",
        )
        stones = {symbol: [] for symbol in "XO"}
        for y, row in enumerate(rows, 1):
            for x, symbol in enumerate(row, 1):
                if symbol in stones:
                    stones[symbol].append((x, y))
        game = Gomoku(9)
        for black_move, white_move in zip(stones["X"], stones["O"]):
            game.play(*black_move)
            game.play(*white_move)

        board_before = game.board.copy()
        state_before = (game.current_player, game.last_move, game.move_count, game.result)
        agent = AlphaBetaAgent()

        move = agent.choose_move(game)

        self.assertEqual(move, (5, 9))
        self.assertEqual(agent.last_reason, "alpha-beta search")
        np.testing.assert_array_equal(game.board, board_before)
        self.assertEqual(
            (game.current_player, game.last_move, game.move_count, game.result), state_before
        )

    def test_agent_plays_the_center_of_an_empty_board(self):
        for size in (9, 11, 15):
            with self.subTest(size=size):
                game = Gomoku(size)
                center = size // 2 + 1
                self.assertEqual(AlphaBetaAgent().choose_move(game), (center, center))
                self.assertEqual(game.move_count, 0)


if __name__ == "__main__":
    unittest.main()
