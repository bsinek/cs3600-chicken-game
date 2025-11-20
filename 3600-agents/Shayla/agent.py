from collections.abc import Callable
from typing import List, Set, Tuple
import os
import json
from collections import deque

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
                Egg difference - your egg count minus enemy egg count
                Accessible egg spots - how many parity-valid egg tiles you can still reach
                Enemy accessible egg spots - how many parity-valid egg tiles the ENEMY can reach
            Turds
                Turd placement - rewards turds when ahead/tied, penalizes when behind
            Danger
                Trapdoor danger - trapdoor probability at your destination, rewards safe zone and heavily penalizes danger
            Territory
                Self territory size - BFS reachability area
                Enemy territory size - BFS reachability area
        
        Heuristsics need to impelement:
            Mobility
                Mobility difference - your mobility minus enemy mobility
            Territory
                Territory cut value - how much enemy territory is cut off by this placement?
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
            'egg_difference': 15.0,
            'self_accessible': 2.0,
            'enemy_accessible': -1.5,

            # turds
            'turd_reward': 10.0,

            # danger
            'trapdoor_danger': -120.0,
            'safe_zone_reward': 5.0,

            # territory
            'self_territory': .8,
            'enemy_territory': -.6,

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
            'territory': self._territory_score(board, my_loc, new_loc)

        }
        # weighted sum
        total = 0.0
        for key, value in scores.items():
            if key == 'danger':
                total += self.weights['trapdoor_danger']*value
                total += self.weights['safe_zone_reward']*(1.0-value)
            elif key == 'egg':
                total += self.weights['egg_reward']*value[0]
                total += self.weights['egg_difference']*value[1]
                total += self.weights['self_accessible']*value[2]
                total += self.weights['enemy_accessible']*value[3]
            elif key == 'turd':
                total += self.weights['turd_reward']*value
            elif key == 'mobility':
                total += self.weights['self_mobility']*value[0]
                total += self.weights['enemy_mobility']*value[1]
                total += self.weights['dist_to_enemy']*value[2]
            elif key == 'territory':
                total += self.weights['self_territory']*value[0]
                total += self.weights['enemy_territory']*value[1]

        scores['total'] = total
        return scores
    
    def _danger_score(self, belief, location):
        # danger of trapdoor
        return belief.get_danger_score(location)
    
    def _egg_score(self, board, new_loc, move_type, my_loc):
        ''' Accessible egg spots - how many parity-valid egg tiles you can still reach
            Enemy accessible egg spots - how many parity-valid egg tiles the ENEMY can reach
            Egg placement - reward laying eggs on empty tiles, penalizes waste
        '''
        placement = 0.0
        difference = 0.0

        # Reward egg laying ONLY on empty tiles (don't waste eggs!)
        if move_type == enums.MoveType.EGG:
            if board.chicken_player.can_lay_egg(new_loc):
                placement = 1.0
                my_eggs = board.chicken_player.get_eggs_laid()
                enemy_eggs = board.chicken_enemy.get_eggs_laid()
                # rewarded when ahead
                difference = max(0, my_eggs-enemy_eggs) / 100.00
            else:
                placement = -1.0  # Penalty for wasting eggs
        
        enemy_loc = board.chicken_enemy.get_location()

        # accessible egg spots
        self_turns_left = board.turns_left_player
        enemy_turns_left = board.turns_left_enemy

        self_parity = board.chicken_player.even_chicken
        enemy_parity = 1 - self_parity

        self_accessible = self._count_accessible(board, my_loc, self_parity, self_turns_left, is_player=True)
        enemy_accessible = self._count_accessible(board, enemy_loc, enemy_parity, enemy_turns_left, is_player=False)

        return (placement, difference, self_accessible, enemy_accessible)
    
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

    def _territory_score(self, board, my_loc, new_loc):
        ''' Self territory size - BFS reachability area
            Enemy territory size - BFS reachability area
        '''
        enemy_loc = board.chicken_enemy.get_location()

        # self territory size
        self_terr_size = len(self._bfs(board, my_loc, is_player=True))
        # enemy territory size
        enemy_terr_size = len(self._bfs(board, enemy_loc, is_player=False))

        return (self_terr_size, enemy_terr_size)



    ''' breadth first search to determine how many blocks are still reachable
            - accounts for all blocking rules
                - CAN move into sq containing own turd or egg
                - CANNOT move into sq containing enemies turd or egg
                - CANNOT move into a sq that shares an edge with enemies turd'''
    def _bfs(self, board, start_loc, is_player):
        visited = set()
        queue = deque([start_loc])
        visited.add(start_loc)

        while queue:
            loc = queue.popleft()

            for direction in enums.Direction:
                next_loc = enums.loc_after_direction(loc, direction)
                if next_loc in visited:
                    continue

                if not board.is_valid_cell(next_loc):
                    continue

                if is_player:
                    # self, check if blocked by enemy
                    if next_loc in board.eggs_enemy or next_loc in board.turds_enemy:
                        continue

                    # sq doesn't directly contain egg or turd 
                    # check for shred edge with turd
                    shared_edge = False
                    for turd_direction in enums.Direction:
                        turd_loc = enums.loc_after_direction(next_loc, turd_direction)
                        if turd_loc in board.turds_enemy:
                            shared_edge = True
                            break
                    if shared_edge:
                        continue
                else:
                     # enemy, check if blocked by self
                    if next_loc in board.eggs_player or next_loc in board.turds_player:
                        continue

                    # sq doesn't directly contain egg or turd 
                    # check for shred edge with turd
                    shared_edge = False
                    for turd_direction in enums.Direction:
                        turd_loc = enums.loc_after_direction(next_loc, turd_direction)
                        if turd_loc in board.turds_player:
                            shared_edge = True
                            break
                    if shared_edge:
                        continue 

                visited.add(next_loc)
                queue.append(next_loc)

        return visited               

from collections.abc import Callable
from typing import List, Set, Tuple
import os
import json
from collections import deque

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
                Egg difference - your egg count minus enemy egg count
                Accessible egg spots - how many parity-valid egg tiles you can still reach
                Enemy accessible egg spots - how many parity-valid egg tiles the ENEMY can reach
            Turds
                Turd placement - rewards turds when ahead/tied, penalizes when behind
            Danger
                Trapdoor danger - trapdoor probability at your destination, rewards safe zone and heavily penalizes danger
            Territory
                Self territory size - BFS reachability area
                Enemy territory size - BFS reachability area
        
        Heuristsics need to impelement:
            Mobility
                Mobility difference - your mobility minus enemy mobility
            Territory
                Territory cut value - how much enemy territory is cut off by this placement?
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
            'egg_difference': 15.0,
            'self_accessible': 2.0,
            'enemy_accessible': -1.5,

            # turds
            'turd_reward': 10.0,

            # danger
            'trapdoor_danger': -120.0,
            'safe_zone_reward': 5.0,

            # territory
            'self_territory': .8,
            'enemy_territory': -.6,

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
            'territory': self._territory_score(board, my_loc, new_loc)

        }
        # weighted sum
        total = 0.0
        for key, value in scores.items():
            if key == 'danger':
                total += self.weights['trapdoor_danger']*value
                total += self.weights['safe_zone_reward']*(1.0-value)
            elif key == 'egg':
                total += self.weights['egg_reward']*value[0]
                total += self.weights['egg_difference']*value[1]
                #total += self.weights['self_accessible']*value[2]
                #total += self.weights['enemy_accessible']*value[3]
            elif key == 'turd':
                total += self.weights['turd_reward']*value
            elif key == 'mobility':
                total += self.weights['self_mobility']*value[0]
                total += self.weights['enemy_mobility']*value[1]
                total += self.weights['dist_to_enemy']*value[2]
            elif key == 'territory':
                total += self.weights['self_territory']*value[0]
                total += self.weights['enemy_territory']*value[1]

        scores['total'] = total
        return scores
    
    def _danger_score(self, belief, location):
        # danger of trapdoor
        return belief.get_danger_score(location)
    
    def _egg_score(self, board, new_loc, move_type):
        """
        Score egg-laying moves, accounting for:
        - Whether the move lays an egg
        - Efficiency (are we ahead?)
        - Accessible spots for future egg laying
        - Turns remaining (some spots may be unreachable before game ends)
        
        Returns:
        (reward, efficiency, my_accessible_effective, enemy_accessible_effective)
        """
        reward = 0.0
        efficiency = 0.0
        
        is_empty = (new_loc not in board.eggs_player and 
                new_loc not in board.eggs_enemy and
                new_loc not in board.turds_player and
                new_loc not in board.turds_enemy)
        
        # Reward/penalty for egg laying
        if move_type == enums.MoveType.EGG and is_empty:
            reward = 1.0
            # Efficiency: how many more eggs can we lay after this?
            my_eggs = board.chicken_player.get_eggs_laid()
            enemy_eggs = board.chicken_enemy.get_eggs_laid()
            efficiency = max(0, my_eggs - enemy_eggs) / 100.0  # Normalize
        elif move_type == enums.MoveType.EGG:
            reward = -0.5  # Penalty for wasting eggs
        
        # Get turns remaining
        my_turns_left = board.turns_left_player
        enemy_turns_left = board.turns_left_enemy
        
        # Accessible egg spots
        my_parity = board.chicken_player.even_chicken
        enemy_parity = 1 - my_parity
        
        my_accessible = self._count_accessible_spots(board, new_loc, my_parity, is_player=True)
        enemy_accessible = self._count_accessible_spots(board, new_loc, enemy_parity, is_player=False)
        
        # Filter accessible spots by turns remaining
        # You can't lay eggs in spots you can't reach in time
        
        # Early game (many turns left): all reachable spots are viable
        # Late game (few turns left): only closest spots matter
        
        # Estimate: average 1 turn to reach a square (rough approximation)
        # More precise: use BFS distance, but that's expensive
        # For now: assume you need ~2 moves per square on average
        
        my_max_reachable = min(my_accessible, my_turns_left // 2)
        enemy_max_reachable = min(enemy_accessible, enemy_turns_left // 2)
        
        # However, if we have many turns, all spots are reachable
        if my_turns_left > 20:
            my_max_reachable = my_accessible  # Plenty of time
        if enemy_turns_left > 20:
            enemy_max_reachable = enemy_accessible  # Plenty of time
        
        # Normalize to [0, 1]
        # Max ~32 spots per parity, but limited by turns
        max_accessible = 32.0
        
        my_accessible_norm = my_max_reachable / max_accessible
        enemy_accessible_norm = enemy_max_reachable / max_accessible
        
        return (reward, efficiency, my_accessible_norm, enemy_accessible_norm)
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

    def _territory_score(self, board, my_loc, new_loc):
        ''' Self territory size - BFS reachability area
            Enemy territory size - BFS reachability area
        '''
        enemy_loc = board.chicken_enemy.get_location()

        # self territory size
        self_terr_size = len(self._bfs(board, my_loc, is_player=True))
        # enemy territory size
        enemy_terr_size = len(self._bfs(board, enemy_loc, is_player=False))

        return (self_terr_size, enemy_terr_size)



    ''' breadth first search to determine how many blocks are still reachable
            - accounts for all blocking rules
                - CAN move into sq containing own turd or egg
                - CANNOT move into sq containing enemies turd or egg
                - CANNOT move into a sq that shares an edge with enemies turd'''
    def _bfs(self, board, start_loc, is_player):
        visited = set()
        queue = deque([start_loc])
        visited.add(start_loc)

        while queue:
            loc = queue.popleft()

            for direction in enums.Direction:
                next_loc = enums.loc_after_direction(loc, direction)
                if next_loc in visited:
                    continue

                if not board.is_valid_cell(next_loc):
                    continue

                if is_player:
                    # self, check if blocked by enemy
                    if next_loc in board.eggs_enemy or next_loc in board.turds_enemy:
                        continue

                    # sq doesn't directly contain egg or turd 
                    # check for shred edge with turd
                    shared_edge = False
                    for turd_direction in enums.Direction:
                        turd_loc = enums.loc_after_direction(next_loc, turd_direction)
                        if turd_loc in board.turds_enemy:
                            shared_edge = True
                            break
                    if shared_edge:
                        continue
                else:
                     # enemy, check if blocked by self
                    if next_loc in board.eggs_player or next_loc in board.turds_player:
                        continue

                    # sq doesn't directly contain egg or turd 
                    # check for shred edge with turd
                    shared_edge = False
                    for turd_direction in enums.Direction:
                        turd_loc = enums.loc_after_direction(next_loc, turd_direction)
                        if turd_loc in board.turds_player:
                            shared_edge = True
                            break
                    if shared_edge:
                        continue 

                visited.add(next_loc)
                queue.append(next_loc)

        return visited               

    def _count_accessible_spots(self, board, from_loc, parity, is_player):
        """
        Count egg-laying spots of given parity reachable from from_loc.
        """
        reachable = self._bfs(board, from_loc, is_player)
        count = 0
        for loc in reachable:
            x, y = loc
            if (x + y) % 2 == parity:
                # Check if empty
                if (loc not in board.eggs_player and loc not in board.eggs_enemy and
                    loc not in board.turds_player and loc not in board.turds_enemy):
                    count += 1
        return count