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
        self.heuristics = Heuristics()
        # move_history used to detect if stuck in a loop (common occurence w Austin)
        self.move_history = []
        # use this to identify which corners we have hit (high priority action item for Shayla)
        self.last_corner_hit = None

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
        best_move = self._select_move(board, moves, time_left)
        
        self.move_history.append((location, best_move))
        return best_move

    def _select_move(self, board, moves, time_left):
        """
        Chooses the best move by evaluating each one.
        """
        best_move = None
        best_score = -np.inf

        for move in moves:
            scores = self.heuristics.evaluate_all(board, move, self.belief, time_left)

            total_score = scores['total']

            if total_score > best_score:
                best_score = total_score
                best_move = move

        return best_move

    
class Heuristics:
    ''' Heuristics currently implemented:
            Mobility
                Enemy mobility - how many immediate legal moves the enemy has
                Self mobility - how many immediate legal moves you have
                Distance to enemy - how close or far you end up
            Eggs
                Egg placement - reward laying eggs on empty tiles, penalizes waste
            Turds
                Turd placement - rewards turds when ahead/tied, penalizes when behind
            Danger
                Trapdoor danger - trapdoor probability at your destination, rewards safe zone and heavily penalizes danger
        
        Heuristsics need to impelement:
            Mobility
                Mobility difference - your mobility minus enemy mobility
            Territory
                Self territory size - BFS reachability area
                Enemy territory size - BFS reachability area
                Territory cut value - how much enemy territory is cut off by this placement?
            Eggs
                Egg difference - your egg count minus enemy egg count
                Accessible egg spots - how many parity-valid egg tiles you can still reach
                Enemy accessible egg spots - how many parity-valid egg tiles the ENEMY can reach
            Fencing
                Fence formation strength - does this egg/turd help create a wall?
                Safe fencing bonus - fencing in a low-danger zone is more valuable
                Territory cut value - how much enemy territory is cut off by this placement? (reused)
            Caging - need to define chokepoint
                Enemy bubble - all tiles the enemy can reach by flood-fill without crossing blocking tiles or any escape chokepoints
                Enemy escape count - number of enemy bubble tiles that border a chokepoint
                Cage tightening value - decrease in enemy bubble size after your move
                Chokepoint pressure - bonus for blocking or reinforcing narrow corridor tiles
                Teleport outcome value - reward or penalize guaranteed teleport conditions depending on spawn-block level
            Misc
                Enemy spawn block level - how many spawn neighbors are blocked
'''
    def __init__(self):
        # Load weights from file if available, otherwise use defaults
        self.weights = self._load_weights()

    def _load_weights(self):

        """
        Load weights from JSON file
        """
        best_weights_path = os.path.join(os.path.dirname(__file__), 'best_weights.json')
        
        if os.path.exists(best_weights_path):
            try:
                with open(best_weights_path, 'r') as f:
                    data = json.load(f)
                    return data['weights']
            except:
                pass
        
        # fallback to default weights
        return {
            # mobility
            'self_mobility': .8,
            'enemy_mobility': -1.5,
            'dist_to_enemy': -.4,

            # eggs
            'egg_reward': 60.0,

            # turds
            'turd_reward': 10.0,

            # danger
            'trapdoor_danger': -120.0,
            'safe_zone_reward': 5.0
        }
    
    def evaluate_all(self, board, move, belief, time_left):
        # evaluate a move across all heuristics
        # returns a dict with individual scores 

        direction, move_type = move
        
        # simulate the move
        my_loc = board.chicken_player.get_location()
        new_loc = enums.loc_after_direction(my_loc, direction)
        
        scores = {
            'danger': self._danger_score(belief, new_loc),
            'egg': self._egg_score(board, new_loc, move_type),
            'turd': self._turd_score(board, new_loc, move_type),
            'mobility': self._mobility_score(board, new_loc),

        }
        # weighted sum
        total = 0.0
        for key, value in scores.items():
            if key == 'danger':
                total += self.weights['trapdoor_danger']*value
                total += self.weights['safe_zone_reward']*(1.0-value)
            elif key == 'egg':
                total += self.weights['egg_reward']*value
            elif key == 'turd':
                total += self.weights['turd_reward']*value
            elif key == 'mobility':
                total += self.weights['self_mobility']*value[0]
                total += self.weights['enemy_mobility']*value[1]
                total += self.weights['dist_to_enemy']*value[2]

        scores['total'] = total
        return scores
    
    def _danger_score(self, belief, location):
        # danger of trapdoor
        return belief.get_danger_score(location)
    
    def _egg_score(self, board, new_loc, move_type):
        score = 0.0
        # Check if new location is empty
        is_empty = (new_loc not in board.eggs_player and 
                   new_loc not in board.eggs_enemy and
                   new_loc not in board.turds_player and
                   new_loc not in board.turds_enemy)

        # Reward egg laying ONLY on empty tiles (don't waste eggs!)
        if move_type == enums.MoveType.EGG:
            if is_empty:
                score = 1.0
            else:
                score = -1.0  # Penalty for wasting eggs
        
        return score
    
    def _turd_score(self, board, new_loc, move_type):
        score = 0.0
        # Smart turd placement - only if we're ahead or tied
        if move_type == enums.MoveType.TURD:
            my_eggs = board.chicken_player.get_eggs_laid()
            their_eggs = board.chicken_enemy.get_eggs_laid()
            
            # Only use turds strategically when ahead or tied
            if my_eggs >= their_eggs:
                score = 1.0
            else:
                # When behind, focus on eggs instead
                score = -1.0
        
        return score
    
    def _mobility_score(self, board, new_loc):
        ''' 3 metrics
                1. how many moves we can make after the move
                2. how many moves the enemy can make after the move
                3. how close we are to the enemy'''
        
        # set up simulation of move
        test_board = board.get_copy()
        test_board.chicken_player.loc = new_loc

        # self mobility
        self_moves = len(test_board.get_valid_moves(enemy=False))

        # enemy mobility
        enemy_moves = len(test_board.get_valid_moves(enemy=True))

        # distance to enemy -> manhattan
        #score decreases as distance increases -> normalize
        enemy_loc = board.chicken_enemy.get_location()
        distance = np.linalg.norm(np.array(new_loc) - np.array(enemy_loc), ord=1)
        dist_score = 1.0/(1.0 + distance)

        #normalize self and enemy moves over max moves
        #max moves = 12 -> 4 adjacent squares max & 3 possible types of moves each
        return (self_moves/ 12.0, enemy_moves/12.0, dist_score)

        