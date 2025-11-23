from collections.abc import Callable
from typing import List, Set, Tuple

import numpy as np
from .trapdoor_belief import TrapdoorBelief
from . import heuristics as h
# remove engine. when submitting to bytefight
from engine.game import *

"""
Bryce Leng Huff is very smart.
"""


class PlayerAgent:

    def __init__(self, board: board.Board, time_left: Callable):
        self.belief = TrapdoorBelief(map_size=board.game_map.MAP_SIZE)
        self.BEAM_WIDTH = 6
        self.SEARCH_DEPTH = 4

    def play(
        self,
        board: board.Board,
        sensor_data: List[Tuple[bool, bool]],
        time_left: Callable,
    ):
        location = board.chicken_player.get_location()
        self.belief.update(location, sensor_data)
        return self.select_move(board)
    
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
        raise NotImplementedError
