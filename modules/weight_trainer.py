"""
Weight optimization module using scipy's differential evolution.
Trains agent weights by playing games and maximizing fitness (win rate + egg margin).
"""

import json
import numpy as np
from pathlib import Path
from scipy.optimize import differential_evolution
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "engine"))
from gameplay import play_game
from game.enums import ResultArbiter


class WeightTrainer:
    """
    Trains agent weights using black-box optimization.
    Evaluates candidates by playing N games and computing fitness.
    """
    
    def __init__(
        self,
        agent_name: str,
        opponent_name: str,
        agents_dir: str,
        games_per_eval: int = 30,
        verbose: bool = True
    ):
        """
        Args:
            agent_name: Name of agent to train (e.g., "Bryce Leng Huff")
            opponent_name: Name of opponent to train against (e.g., "Shayla")
            agents_dir: Path to 3600-agents directory
            games_per_eval: Number of games to play per weight evaluation
            verbose: Whether to print progress updates
        """
        self.agent_name = agent_name
        self.opponent_name = opponent_name
        self.agents_dir = Path(agents_dir)
        self.games_per_eval = games_per_eval
        self.verbose = verbose
        
        self.agent_dir = self.agents_dir / agent_name
        self.weights_file = self.agent_dir / "best_weights.json"
        
        self.eval_count = 0
        self.best_fitness = -np.inf
        self.best_weights = None
        
    def play_games(self, weights: np.ndarray) -> tuple[float, float, float]:
        """
        Play games with given weights and return statistics.
        
        Returns:
            (win_rate, avg_egg_margin, fitness)
        """
        # Save weights temporarily
        self._save_weights(weights)
        
        wins = 0
        losses = 0
        ties = 0
        egg_margins = []
        
        for i in range(self.games_per_eval):
            try:
                final_board, _, _, err_a, err_b = play_game(
                    str(self.agents_dir),
                    str(self.agents_dir),
                    self.agent_name,
                    self.opponent_name,
                    display_game=False,
                    delay=0.0,
                    clear_screen=False,
                    record=False,
                    limit_resources=False,
                )
                
                winner = final_board.get_winner()
                
                # Determine winner from player A perspective (our agent)
                if winner.name == "PLAYER_A":
                    wins += 1
                elif winner.name == "PLAYER_B":
                    losses += 1
                else:
                    ties += 1
                
                # Calculate egg margin (positive = we're ahead)
                # Player A is our agent, Player B is opponent
                if final_board.is_as_turn:
                    our_eggs = final_board.chicken_player.get_eggs_laid()
                    their_eggs = final_board.chicken_enemy.get_eggs_laid()
                else:
                    our_eggs = final_board.chicken_enemy.get_eggs_laid()
                    their_eggs = final_board.chicken_player.get_eggs_laid()
                
                egg_margin = our_eggs - their_eggs
                egg_margins.append(egg_margin)
                
            except Exception as e:
                if self.verbose:
                    print(f"Game {i+1} crashed: {e}")
                losses += 1
                egg_margins.append(-100)  # Penalty for crashes
        
        win_rate = wins / self.games_per_eval
        avg_egg_margin = np.mean(egg_margins)
        
        # Fitness: win rate is primary, egg margin is secondary
        # Normalize egg margin to roughly 0-1 scale (typical margins are -50 to +50)
        fitness = win_rate + 0.1 * (avg_egg_margin / 100.0)
        
        return win_rate, avg_egg_margin, fitness
    
    def objective(self, weights: np.ndarray) -> float:
        """
        Objective function for scipy.optimize (returns negative fitness for minimization).
        """
        self.eval_count += 1
        
        win_rate, avg_margin, fitness = self.play_games(weights)
        
        if self.verbose:
            print(f"\nEval {self.eval_count}:")
            print(f"  Win rate: {win_rate:.3f}")
            print(f"  Avg egg margin: {avg_margin:.2f}")
            print(f"  Fitness: {fitness:.4f}")
            print(f"  Weights: {weights}")
        
        # Track best
        if fitness > self.best_fitness:
            self.best_fitness = fitness
            self.best_weights = weights.copy()
            if self.verbose:
                print(f"  *** NEW BEST! ***")
        
        # Return negative for minimization
        return -fitness
    
    def train(
        self,
        bounds: list[tuple[float, float]],
        maxiter: int = 50,
        popsize: int = 10,
        workers: int = 1,
        seed: int = None
    ) -> np.ndarray:
        """
        Train weights using differential evolution.
        
        Args:
            bounds: List of (min, max) tuples for each weight
            maxiter: Maximum number of generations
            popsize: Population size (multiplied by len(bounds))
            workers: Number of parallel workers (use 1 for sequential)
            seed: Random seed for reproducibility
            
        Returns:
            Optimized weights array
        """
        if self.verbose:
            print(f"Starting training:")
            print(f"  Agent: {self.agent_name}")
            print(f"  Opponent: {self.opponent_name}")
            print(f"  Games per eval: {self.games_per_eval}")
            print(f"  Max iterations: {maxiter}")
            print(f"  Population size: {popsize}")
            print(f"  Num weights: {len(bounds)}")
        
        result = differential_evolution(
            self.objective,
            bounds,
            maxiter=maxiter,
            popsize=popsize,
            workers=workers,
            seed=seed,
            disp=self.verbose,
            polish=False,  # Don't use L-BFGS-B polishing (noisy objective)
        )
        
        if self.verbose:
            print(f"\nTraining complete!")
            print(f"  Best fitness: {self.best_fitness:.4f}")
            print(f"  Best weights: {self.best_weights}")
        
        # Save best weights
        self._save_weights(self.best_weights)
        
        return self.best_weights
    
    def _save_weights(self, weights: np.ndarray):
        """Save weights to JSON file."""
        with open(self.weights_file, 'w') as f:
            json.dump(weights.tolist(), f, indent=2)
    
    def _load_initial_weights(self) -> np.ndarray:
        """Load initial weights from JSON file."""
        if self.weights_file.exists():
            with open(self.weights_file, 'r') as f:
                return np.array(json.load(f))
        return None
