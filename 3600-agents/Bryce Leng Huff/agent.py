from collections.abc import Callable
from typing import List, Set, Tuple
from collections import deque

import numpy as np
from .trapdoor_belief import TrapdoorBelief
from . import heuristics as h
try:
    from game import *
except ImportError:
    from engine.game import *

"""
Bryce Leng Huff is very smart.
"""


class PlayerAgent:
    """
    /you may add functions, however, __init__ and play are the entry points for
    your program and should not be changed.
    """

    def __init__(self, board: board.Board, time_left: Callable):
        pass

    def play(
        self,
        board: board.Board,
        sensor_data: List[Tuple[bool, bool]],
        time_left: Callable,
    ):
        raise NotImplementedError
