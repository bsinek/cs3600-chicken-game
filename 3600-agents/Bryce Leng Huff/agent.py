from collections.abc import Callable
from typing import List, Set, Tuple

import numpy as np
from .trapdoor_belief import TrapdoorBelief
from . import heuristics as h
# remove engine. when submitting to byteflight
from game import *

"""
Bryce Leng Huff is very smart.
"""


class PlayerAgent:

    def __init__(self, board: board.Board, time_left: Callable):
        self.belief = TrapdoorBelief(map_size=board.game_map.MAP_SIZE)
        self.BEAM_WIDTH = 6
        self.SEARCH_DEPTH = 4
        self.prev_board = None

    def play(
        self,
        board: board.Board,
        sensor_data: List[Tuple[bool, bool]],
        time_left: Callable,
    ):
        location = board.chicken_player.get_location()
        self.belief.update(location, sensor_data)
        self.detect_trapdoor(board)
        self.prev_board = board.get_copy()
        return self.select_move(board)
    
    def detect_trapdoor(self, board: board.Board):
        if self.prev_board is None:
            return
        player = board.chicken_player
        enemy = board.chicken_enemy
        prev_player = self.prev_board.chicken_player
        prev_enemy = self.prev_board.chicken_enemy
        
        # check if we fell into a trapdoor on our last turn
        # we are at spawn now, we were not at spawn before, and enemy gained 4 eggs
        if (player.get_location() == player.get_spawn() and 
            prev_player.get_location() != player.get_spawn() and
            enemy.get_eggs_laid() == prev_enemy.get_eggs_laid() + 4):
            self.belief.mark_found(prev_player.get_location())
        
        # check if enemy fell into a trapdoor on their last turn
        # they are at spawn now, they were not at spawn before, and we gained 4 eggs
        if (enemy.get_location() == enemy.get_spawn() and 
            prev_enemy.get_location() != enemy.get_spawn() and
            player.get_eggs_laid() == prev_player.get_eggs_laid() + 4):
            self.belief.mark_found(prev_enemy.get_location())
    
    def select_move(self, board: board.Board):
        """
        Root-level move selection with beam search.
        Evaluates all legal moves, prunes to top BEAM_WIDTH candidates,
        then performs deep OMS search on pruned set to find best move.
        """
        top_moves = self.top_k_moves(board, k=self.BEAM_WIDTH)
        best_score = -np.inf
        best_move = None
        for _, move, child_board in top_moves:
            leaf_score = self.oms_search(child_board, self.SEARCH_DEPTH - 1, enemy=True)
            if leaf_score > best_score:
                best_score = leaf_score
                best_move = move
        return best_move
    
    def top_k_moves(self, board: board.Board, k):
        """
        Evaluate all children with static evaluation and return top k moves
        as (score, move, child_board) tuples sorted by score descending.
        Relies on board being passed in from correct perspective.
        """
        moves = []
        for move in board.get_valid_moves():
            child_board = board.forecast_move(*move)
            score = self.evaluate(child_board)
            moves.append((score, move, child_board))
        
        moves.sort(key=lambda m: m[0], reverse=True)
        return moves[:k]
    
    def oms_search(self, board: board.Board, depth, enemy):
        """
        Opponent Model Search (OMS): recursive game tree search.
        - Our turn (enemy=False): maximize over all moves with full recursion
        - Enemy turn (enemy=True): greedily pick best move using evaluate(), no recursion
        Returns score from our perspective (higher = better for us).
        """
        if depth == 0 or board.is_game_over():
            return self.evaluate(board)
        
        if not enemy:
            # our turn: beam search top k moves recursively
            best_score = -np.inf
            for _, _, child_board in self.top_k_moves(board, k=self.BEAM_WIDTH):
                leaf_score = self.oms_search(child_board, depth - 1, enemy=True)
                best_score = max(best_score, leaf_score)
            return best_score
        else:
            # enemy turn: flip perspective, pick greedy best move
            board.reverse_perspective()
            enemy_move = self.top_k_moves(board, k=1)
            child_board = enemy_move[0][2]
            board.reverse_perspective()
            return self.oms_search(child_board, depth - 1, enemy=False)

    def evaluate(self, board: board.Board):
        """
        Static evaluation function from current player's perspective.
        Higher scores = better position for chicken_player.
        Must handle terminal states (game_over) and return large +/- values for wins/losses.
        """
        # terminal state check
        if board.is_game_over():
            winner = board.get_winner()
            if winner == board.chicken_player:
                return 1e5
            elif winner == board.chicken_enemy:
                return -1e5
            else:
                return 0
        
        # heuristics + trapdoor belief feature vector        
        features = np.array([
            h.self_mobility(board),
            h.enemy_mobility(board),
            h.mobility_diff(board),
            h.mobility_diff_squared(board),
            h.distance_to_enemy(board),
            h.self_territory(board),
            h.enemy_territory(board),
            h.territory_diff(board),
            h.territory_diff_squared(board),
            h.self_eggs(board),
            h.enemy_eggs(board),
            h.egg_diff(board),
            h.egg_diff_squared(board),
            h.self_accessible_eggs(board),
            h.enemy_accessible_eggs(board),
            h.accessible_eggs_diff(board),
            h.accessible_eggs_diff_squared(board),
            h.egg_density(board, radius=2),
            h.egg_potential_next(board),
            h.enemy_corners_available(board),
            h.self_corners_available(board),
            h.turds_left(board),
            self.belief.get_danger(board.chicken_player.get_location()),
            self.belief.get_danger(board.chicken_enemy.get_location()),
        ], dtype=np.float64)
        
        # placeholder weights (replace with trained weights later)
        weights = np.array([
            5.0,     # self_mobility (increased slightly)
            -5.0,    # enemy_mobility (increased slightly)
            15.0,    # mobility_diff (increased from 8.0)
            0.1,     # mobility_diff_squared (increased from 0.05)
            0.0,     # distance_to_enemy (neutral - let training decide strategy)
            0.2,     # self_territory (increased from 0.1)
            -0.2,    # enemy_territory (increased from -0.1)
            20.0,    # territory_diff (increased from 10.0)
            0.05,    # territory_diff_squared (increased from 0.02)
            500.0,   # self_eggs (MASSIVELY increased from 200 - eggs are the goal!)
            -200.0,  # enemy_eggs (increased penalty)
            300.0,   # egg_diff (MASSIVELY increased from 100)
            5.0,     # egg_diff_squared (increased from 1.5)
            2.0,     # self_accessible_eggs (increased from 1.0)
            -1.5,    # enemy_accessible_eggs (increased from -0.8)
            5.0,     # accessible_eggs_diff (increased from 2.0)
            0.2,     # accessible_eggs_diff_squared (increased from 0.1)
            -0.05,   # egg_density (further reduced penalty)
            50.0,    # egg_potential_next (MASSIVELY increased from 20.0)
            -20.0,   # enemy_corners_available (increased from -15.0)
            30.0,    # self_corners_available (increased from 20.0)
            50.0,    # turds_left (MASSIVELY increased from 15.0 - conserve turds!)
            -100.0,  # my_trapdoor_danger (heavily penalize)
            50.0,    # enemy_trapdoor_danger (reward enemy danger)
        ], dtype=np.float64)
        
        return weights.T @ features
