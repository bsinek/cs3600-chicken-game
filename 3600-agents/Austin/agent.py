from collections.abc import Callable
from typing import List, Set, Tuple

import numpy as np
from game import *
from .trapdoor_belief import TrapdoorBelief


class PlayerAgent:
    """
    you may add functions, however, __init__ and play are the entry points for
    your program and should not be changed.
    """

    def __init__(self, board: board.Board, time_left: Callable):
        self.belief = TrapdoorBelief(map_size=board.game_map.MAP_SIZE)

    def play(
        self,
        board: board.Board,
        sensor_data: List[Tuple[bool, bool]],
        time_left: Callable,
    ):
        location = board.chicken_player.get_location()
        
        # update trapdoor beliefs with sensor data
        self.belief.update(location, sensor_data)
        
        # mark any found trapdoors
        for trap_location in board.found_trapdoors:
            self.belief.mark_found(trap_location)
        
        # get valid moves and choose best one
        moves = board.get_valid_moves()
        best_move = self._select_move(board, moves)
        
        return best_move

    def _select_move(self, board, moves):
        """
        Chooses the best move by evaluating each one.
        """
        best_move = None
        best_score = -np.inf

        for move in moves:
            score = self._evaluate_move(board, move)

            if score > best_score:
                best_score = score
                best_move = move

        return best_move

    def _evaluate_move(self, board, move):
        """
        Assign a heuristic score to a move.
        """
        direction, move_type = move
        
        # simulate the move
        my_loc = board.chicken_player.get_location()
        new_loc = enums.loc_after_direction(my_loc, direction)
        
        score = 0.0

        # Danger penalty
        danger = self.belief.get_danger_score(new_loc)
        score -= danger * 1000.0

        # Reward egg laying
        if move_type == enums.MoveType.EGG:
            score += 100.0

        # Reward turd placement
        if move_type == enums.MoveType.TURD:
            score += 5.0

        # Move toward opponent
        opp_spawn = board.chicken_enemy.get_spawn()
        dist_before = abs(my_loc[0] - opp_spawn[0]) + abs(my_loc[1] - opp_spawn[1])
        dist_after = abs(new_loc[0] - opp_spawn[0]) + abs(new_loc[1] - opp_spawn[1])
        score += (dist_before - dist_after)

        return score