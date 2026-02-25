"""
Heuristic evaluation functions for the Chicken Game agent.

This module provides utility heuristics for agents,
working purely as feature extractors for board states.
"""

from .search_context import SearchContext, get_valid_neighbors, flood_fill
from game.enums import MoveType
from game.board import Board, manhattan_distance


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
def self_territory(board: Board, ctx: SearchContext=None):
    '''Returns: number of tiles we can reach via flood-fill'''
    if ctx is None:
        ff = flood_fill(board, enemy=False)
    else:
        ff = ctx.self_ff
    return len(ff)

def enemy_territory(board: Board, ctx: SearchContext=None):
    '''Returns: number of tiles enemy can reach via flood-fill'''
    if ctx is None:
        ff = flood_fill(board, enemy=True)
    else:
        ff = ctx.enemy_ff
    return len(ff)

def territory_diff(board: Board, ctx: SearchContext=None):
    '''Returns: our reachable area minus enemy reachable area'''
    return self_territory(board, ctx) - enemy_territory(board, ctx)

def territory_diff_squared(board: Board, ctx: SearchContext=None):
    '''Returns: squared territory difference - rewards large territorial advantages'''
    return territory_diff(board, ctx) ** 2

# def enemy_caged(board: Board, threshold, ctx: SearchContext=None):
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

def self_accessible_eggs(board: Board, ctx: SearchContext=None):
    '''Returns: number of parity-valid egg tiles we can still reach'''
    if ctx is None:
        ff = flood_fill(board, enemy=False)
    else:
        ff = ctx.self_ff
    accessible = [loc for loc in ff if board.can_lay_egg_at_loc(loc)]
    return len(accessible)

def enemy_accessible_eggs(board: Board, ctx: SearchContext=None):
    '''Returns: number of parity-valid egg tiles enemy can still reach'''
    if ctx is None:
        ff = flood_fill(board, enemy=True)
    else:
        ff = ctx.enemy_ff
    board.reverse_perspective()
    accessible = [loc for loc in ff if board.can_lay_egg_at_loc(loc)]
    board.reverse_perspective()
    return len(accessible)

def accessible_eggs_diff(board: Board, ctx: SearchContext=None):
    '''Returns: our accessible eggs minus enemy accessible eggs'''
    return self_accessible_eggs(board, ctx) - enemy_accessible_eggs(board, ctx)

def accessible_eggs_diff_squared(board: Board, ctx: SearchContext=None):
    '''Returns: squared accessible eggs difference - emphasizes future potential advantage'''
    return accessible_eggs_diff(board, ctx) ** 2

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
def corner_progress(board: Board, ctx: SearchContext=None):
    '''Returns: Manhattan distance to nearest available and reachable corner (0 if no corners available)'''
    if ctx is None:
        ff = flood_fill(board, enemy=False)
    else:
        ff = ctx.self_ff
    loc = board.chicken_player.get_location()
    size = board.game_map.MAP_SIZE - 1
    corners = [(0, 0), (size, size)] if board.chicken_player.even_chicken == 0 else [(0, size), (size, 0)]
    occupied = board.eggs_player | board.turds_player
    available_corners = [corner for corner in corners if corner not in occupied and corner in ff]
    if not available_corners:
        return 0
    return -min(manhattan_distance(loc, corner) for corner in available_corners)

def enemy_corners_available(board: Board, ctx: SearchContext=None):
    '''Returns: number of enemy corners still available for them to claim - higher is worse for us'''
    if ctx is None:
        ff = flood_fill(board, enemy=True)
    else:
        ff = ctx.enemy_ff
    size = board.game_map.MAP_SIZE - 1
    corners = [(0, 0), (size, size)] if board.chicken_enemy.even_chicken == 0 else [(0, size), (size, 0)]
    occupied = board.eggs_enemy | board.turds_enemy
    return sum(1 for corner in corners if corner in ff and corner not in occupied)

def self_corners_available(board: Board, ctx: SearchContext=None):
    '''Returns: number of our corners still available for us to claim'''
    if ctx is None:
        ff = flood_fill(board, enemy=False)
    else:
        ff = ctx.self_ff
    size = board.game_map.MAP_SIZE - 1
    corners = [(0, 0), (size, size)] if board.chicken_player.even_chicken == 0 else [(0, size), (size, 0)]
    occupied = board.eggs_player | board.turds_player
    return sum(1 for corner in corners if corner in ff and corner not in occupied)

# ============================
# Turds
# ============================
def turds_left(board: Board):
    '''Returns: number of turds we still have remaining'''
    return board.chicken_player.get_turds_left()
