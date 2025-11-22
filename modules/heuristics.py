"""
Heuristic evaluation functions for the Chicken Game agent.

This module provides utility heuristics for agents,
working purely as feature extractors for board states.
"""

import numpy as np


# ============================
# Mobility
# ============================
def self_mobility(board):
    '''Returns: number of legal moves available to us'''
    raise NotImplementedError

def enemy_mobility(board):
    '''Returns: number of legal moves available to enemy'''
    raise NotImplementedError

def mobility_diff(board):
    '''Returns: our mobility minus enemy mobility'''
    raise NotImplementedError

def mobility_diff_squared(board):
    '''Returns: squared mobility difference - emphasizes mobility advantages'''
    raise NotImplementedError

def distance_to_enemy(board):
    '''Returns: manhattan distance between chickens'''
    raise NotImplementedError

# ============================
# Territory
# ============================
def self_territory(board):
    '''Returns: number of tiles we can reach via flood-fill'''
    raise NotImplementedError

def enemy_territory(board):
    '''Returns: number of tiles enemy can reach via flood-fill'''
    raise NotImplementedError

def territory_diff(board):
    '''Returns: our reachable area minus enemy reachable area'''
    raise NotImplementedError

def territory_diff_squared(board):
    '''Returns: squared territory difference - rewards large territorial advantages'''
    raise NotImplementedError

def enemy_caged(board):
    '''Returns: 1 if enemy territory is less than threshold, else 0'''
    raise NotImplementedError

# ============================
# Eggs
# ============================
def self_eggs(board):
    '''Returns: total number of eggs we have laid'''
    raise NotImplementedError

def enemy_eggs(board):
    '''Returns: total number of eggs enemy has laid'''
    raise NotImplementedError

def egg_diff(board):
    '''Returns: our eggs minus enemy eggs'''
    raise NotImplementedError

def egg_diff_squared(board):
    '''Returns: squared egg difference - rewards big leads heavily'''
    raise NotImplementedError

def self_accessible_eggs(board):
    '''Returns: number of parity-valid egg tiles we can still reach'''
    raise NotImplementedError

def enemy_accessible_eggs(board):
    '''Returns: number of parity-valid egg tiles enemy can still reach'''
    raise NotImplementedError

def accessible_eggs_diff(board):
    '''Returns: our accessible eggs minus enemy accessible eggs'''
    raise NotImplementedError

def accessible_eggs_diff_squared(board):
    '''Returns: squared accessible eggs difference - emphasizes future potential advantage'''
    raise NotImplementedError

# ============================
# Corners
# ============================
def corners_denied(board):
    '''Returns: number of enemy corners they can no longer reach'''
    raise NotImplementedError

def corners_claimed(board):
    '''Returns: number of our corners we can still reach'''
    raise NotImplementedError

# ============================
# Turds
# ============================
def turds_left(board):
    '''Returns: number of turds we still have remaining'''
    raise NotImplementedError

# ============================
# Trapdoors
# ============================
def trap_danger(board):
    '''Returns: trapdoor danger probability at our current location'''
    raise NotImplementedError

def trap_entropy(board):
    '''Returns: overall uncertainty in trapdoor beliefs'''
    raise NotImplementedError