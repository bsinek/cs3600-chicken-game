from collections.abc import Callable
from typing import List, Set, Tuple
from collections import deque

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
        top_moves = self.get_top_moves(board, enemy=False)
        best_score = -np.inf
        best_move = None

        for _, move, child_board in top_moves:
            leaf_node_score = self.maxmax(child_board, self.SEARCH_DEPTH - 1, enemy=True)
            if leaf_node_score > best_score:
                best_score = leaf_node_score
                best_move = move
        return best_move
    
    def maxmax(self, board: board.Board, depth, enemy):
        if depth == 0 or board.is_game_over():
            return self.evaluate(board)
        
        top_moves = self.get_top_moves(board, enemy=enemy)
        best_score = -np.inf
        
        for _, _, child_board in top_moves:
            leaf_node_score = self.maxmax(child_board, depth - 1, enemy=not enemy)
            best_score = max(best_score, leaf_node_score)
        return best_score 
        
    def get_top_moves(self, board: board.Board, enemy=False):
        if enemy:
            board.reverse_perspective()
        moves = []
        for move in board.get_valid_moves():
            child_board = board.forecast_move(*move)
            score = self.evaluate(child_board)
            moves.append((score, move, child_board))
        
        if enemy:
            board.reverse_perspective()
        moves.sort(key=lambda move: move[0], reverse=True)
        return moves[:self.BEAM_WIDTH]

    def evaluate(self, board: board.Board):
        raise NotImplementedError
