from collections.abc import Callable
from typing import List, Set, Tuple
import os
import json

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
        
        # Load weights from file if available, otherwise use defaults
        self.weights = self._load_weights()

    def _load_weights(self):
        """Load weights from JSON file, with fallback to defaults."""
        # Try current_weights.json first (used during training)
        current_weights_path = os.path.join(os.path.dirname(__file__), 'current_weights.json')
        best_weights_path = os.path.join(os.path.dirname(__file__), 'best_weights.json')
        
        # Try current weights (for training)
        if os.path.exists(current_weights_path):
            try:
                with open(current_weights_path, 'r') as f:
                    data = json.load(f)
                    return data['weights']
            except:
                pass
        
        # Try best weights (for competition)
        if os.path.exists(best_weights_path):
            try:
                with open(best_weights_path, 'r') as f:
                    data = json.load(f)
                    return data['weights']
            except:
                pass
        
        # Fallback to default weights
        return {
            'danger_penalty': 689.78,
            'egg_reward': 50.00,
            'turd_reward': 8.11,
            'distance_bonus': 5.43
        }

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
        score -= danger * self.weights['danger_penalty']

        # Check if new location is empty
        is_empty = (new_loc not in board.eggs_player and 
                   new_loc not in board.eggs_enemy and
                   new_loc not in board.turds_player and
                   new_loc not in board.turds_enemy)

        # Reward egg laying ONLY on empty tiles (don't waste eggs!)
        if move_type == enums.MoveType.EGG:
            if is_empty:
                score += self.weights['egg_reward']
            else:
                score -= self.weights['egg_reward']  # Penalty for wasting eggs

        # Smart turd placement - only if we're ahead or tied
        if move_type == enums.MoveType.TURD:
            my_eggs = board.chicken_player.get_eggs_laid()
            their_eggs = board.chicken_enemy.get_eggs_laid()
            
            # Only use turds strategically when ahead or tied
            if my_eggs >= their_eggs:
                score += self.weights['turd_reward']
            else:
                # When behind, focus on eggs instead
                score -= self.weights['turd_reward']

        # Prefer exploring empty areas
        if is_empty:
            score += self.weights['distance_bonus']

        return score