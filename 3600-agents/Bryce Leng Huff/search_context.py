from collections import deque
from game.board import Board
from game.enums import loc_after_direction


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


class SearchContext:
    """
    Computes and caches floodfills once per board evaluation.
    """

    def __init__(self, board: Board):
        self.self_ff = flood_fill(board, enemy=False)
        self.enemy_ff = flood_fill(board, enemy=True)
