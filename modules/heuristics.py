"""
Heuristic evaluation functions for the Chicken Game agent.

This module provides utility heuristics for agents,
working purely as feature extractors for board states.
"""

from collections import deque
import numpy as np
from .trapdoor_belief import TrapdoorBelief
try:
    from game.enums import Direction, MoveType, loc_after_direction
    from game.board import Board, manhattan_distance
except ImportError:
    from engine.game.enums import Direction, MoveType, loc_after_direction
    from engine.game.board import Board, manhattan_distance


def flood_fill(board: Board, enemy=False):
    start_loc = board.chicken_enemy.get_location() if enemy else board.chicken_player.get_location()
    queue = deque([start_loc])
    visited = set([start_loc])
    while queue:
        loc = queue.popleft()
        for neighbor in get_valid_neighbors(board, loc, enemy=enemy):
            if neighbor not in visited:
                queue.append(neighbor)
                visited.add(neighbor)
    return visited

def get_valid_neighbors(board: Board, loc, enemy=False):
    chicken = board.chicken_enemy if enemy else board.chicken_player
    original_loc = chicken.loc
    chicken.loc = loc
    valid_moves = board.get_valid_moves(enemy=enemy)
    chicken.loc = original_loc
    neighbors = set(loc_after_direction(loc, dir) for dir, _ in valid_moves)
    return neighbors


# ============================
# Mobility
# ============================
def self_mobility(board: Board):
    '''Returns: number of legal moves available to us'''
    loc = board.chicken_player.get_location()
    return len(get_valid_neighbors(board, loc, enemy=False))

def enemy_mobility(board: Board):
    '''Returns: number of legal moves available to enemy'''
    loc = board.chicken_enemy.get_location()
    return len(get_valid_neighbors(board, loc, enemy=True))

def mobility_diff(board: Board):
    '''Returns: our mobility minus enemy mobility'''
    return self_mobility(board) - enemy_mobility(board)

def mobility_diff_squared(board: Board):
    '''Returns: squared mobility difference - emphasizes mobility advantages'''
    return mobility_diff(board) ** 2

def distance_to_enemy(board: Board):
    '''Returns: manhattan distance between chickens'''
    self_loc = board.chicken_player.get_location()
    enemy_loc = board.chicken_enemy.get_location()
    return manhattan_distance(self_loc, enemy_loc)

# ============================
# Territory
# ============================
def self_territory(board: Board):
    '''Returns: number of tiles we can reach via flood-fill'''
    return len(flood_fill(board, enemy=False))

def enemy_territory(board: Board):
    '''Returns: number of tiles enemy can reach via flood-fill'''
    return len(flood_fill(board, enemy=True))

def territory_diff(board: Board):
    '''Returns: our reachable area minus enemy reachable area'''
    return self_territory(board) - enemy_territory(board)

def territory_diff_squared(board: Board):
    '''Returns: squared territory difference - rewards large territorial advantages'''
    return territory_diff(board) ** 2

# def enemy_caged(board: Board, threshold):
#     '''Returns: 1 if enemy territory is less than threshold, else 0'''
#     return enemy_territory(board) < threshold

# ============================
# Eggs
# ============================
def self_eggs(board: Board):
    '''Returns: total number of eggs we have laid'''
    return board.chicken_player.get_eggs_laid()

def enemy_eggs(board: Board):
    '''Returns: total number of eggs enemy has laid'''
    return board.chicken_enemy.get_eggs_laid()

def egg_diff(board: Board):
    '''Returns: our eggs minus enemy eggs'''
    return self_eggs(board) - enemy_eggs(board)

def egg_diff_squared(board: Board):
    '''Returns: squared egg difference - rewards big leads heavily'''
    return egg_diff(board) ** 2

def self_accessible_eggs(board: Board):
    '''Returns: number of parity-valid egg tiles we can still reach'''
    reachable = flood_fill(board, enemy=False)
    accessible = [loc for loc in reachable if board.can_lay_egg_at_loc(loc)]
    return len(accessible)

def enemy_accessible_eggs(board: Board):
    '''Returns: number of parity-valid egg tiles enemy can still reach'''
    reachable = flood_fill(board, enemy=True)
    board.reverse_perspective()
    accessible = [loc for loc in reachable if board.can_lay_egg_at_loc(loc)]
    board.reverse_perspective()
    return len(accessible)

def accessible_eggs_diff(board: Board):
    '''Returns: our accessible eggs minus enemy accessible eggs'''
    return self_accessible_eggs(board) - enemy_accessible_eggs(board)

def accessible_eggs_diff_squared(board: Board):
    '''Returns: squared accessible eggs difference - emphasizes future potential advantage'''
    return accessible_eggs_diff(board) ** 2

def egg_density(board: Board, radius):
    '''Returns: count of our eggs within radius of current location - discourages areas already covered by our eggs'''
    loc = board.chicken_player.get_location()
    laid_eggs = board.eggs_player
    return sum(1 for egg_loc in laid_eggs if manhattan_distance(loc, egg_loc) <= radius)

def egg_potential_next(board: Board):
    '''Returns: number of valid egg-laying moves available from current position'''
    valid_moves = board.get_valid_moves(enemy=False)
    return sum(1 for _, type in valid_moves if type == MoveType.EGG)

# ============================
# Corners
# ============================
def enemy_corners_available(board: Board):
    '''Returns: number of enemy corners still available for them to claim - higher is worse for us'''
    reachable = flood_fill(board, enemy=True)
    size = board.game_map.MAP_SIZE - 1
    corners = [(0, 0), (size, size)] if board.chicken_enemy.even_chicken == 0 else [(0, size), (size, 0)]
    occupied = board.eggs_enemy | board.turds_enemy
    return sum(1 for corner in corners if corner in reachable and corner not in occupied)

def self_corners_available(board: Board):
    '''Returns: number of our corners still available for us to claim'''
    reachable = flood_fill(board, enemy=False)
    size = board.game_map.MAP_SIZE - 1
    corners = [(0, 0), (size, size)] if board.chicken_player.even_chicken == 0 else [(0, size), (size, 0)]
    occupied = board.eggs_player | board.turds_player
    return sum(1 for corner in corners if corner in reachable and corner not in occupied)

# ============================
# Turds
# ============================
def turds_left(board: Board):
    '''Returns: number of turds we still have remaining'''
    return board.chicken_player.get_turds_left()
