"""
Training script for Bryce Leng Huff's weights.
Uses differential evolution to optimize weights against Shayla.

Usage:
    WARNING: WILL 5 HOURS, ONLY RUN THIS ON PACE
    python "3600-agents/Bryce Leng Huff/train_weights.py" --games 4 --maxiter 3 --popsize 2
"""

import argparse
import json
import subprocess
import sys
import re
import numpy as np
from pathlib import Path
from scipy.optimize import differential_evolution
from loss_function import StateEvaluator


def run_game(agent_name, opponent_name, repo_root):
    """Run a single game and return the winner and egg counts."""
    result = subprocess.run(
        [sys.executable, "engine/run_local_agents.py", agent_name, opponent_name],
        capture_output=True,
        text=True,
        cwd=repo_root
    )
    
    # Parse output to determine winner and egg margin
    output = result.stdout + result.stderr
    
    # DEBUG: Check if we're getting output
    if len(output) < 100:
        print(f"  [DEBUG] Short output ({len(output)} chars), game may have crashed")
    
    # Look for winner line
    winner = None
    if "PLAYER_A wins" in output:
        winner = "A"
    elif "PLAYER_B wins" in output:
        winner = "B"
    elif "TIE" in output:
        winner = "TIE"
    
    # Try to extract egg counts from board display
    # Look for "EGGS  A:XX B:YY" pattern - grab the LAST occurrence (final state)
    egg_matches = re.findall(r'EGGS\s+A:\s*(\d+)\s+B:\s*(\d+)', output)
    if egg_matches:
        # Take the last match (final board state)
        eggs_a = int(egg_matches[-1][0])
        eggs_b = int(egg_matches[-1][1])
    else:
        eggs_a = eggs_b = 0
        print(f"  [DEBUG] No egg counts found in output")
    
    return winner, eggs_a, eggs_b, output


def evaluate_weights(weights, agent_name, opponent_name, games_per_eval, weights_file, repo_root, use_loss_function):
    """Evaluate a set of weights by playing N games."""
    # Note: We don't save here - only objective() saves when it's the best
    
    wins = losses = ties = 0
    egg_margins = []
    quality_scores = []

    evaluator = StateEvaluator() if use_loss_function else None
    
    for i in range(games_per_eval):
        try:
            winner, eggs_a, eggs_b, output = run_game(agent_name, opponent_name, repo_root)
            
            if winner == "A":
                wins += 1
            elif winner == "B":
                losses += 1
            else:
                ties += 1
            
            egg_margin = eggs_a - eggs_b
            egg_margins.append(egg_margin)

            if use_loss_function and evaluator:
                quality = evaluator.evaluate(winner, eggs_a, eggs_b, output)
                quality_scores.append(quality)
            
        except Exception as e:
            print(f"Game {i+1} failed: {e}")
            losses += 1
            egg_margins.append(-100)
            if use_loss_function and evaluator:
                quality_scores.append(0.0)
    
    win_rate = wins / games_per_eval
    avg_margin = np.mean(egg_margins)
    
    # Fitness: win rate + small bonus for egg margin
    # combine win rate and quality score if loss_function in use
    if use_loss_function and quality_scores:
        avg_quality = np.mean(quality_scores)
        # note: loss function already takes into account the egg margin
        fitness = 0.6 * win_rate + 0.4 * avg_quality 
    else:
        fitness = win_rate + 0.1 * (avg_margin / 100.0)
    
    return win_rate, avg_margin, fitness


def objective(weights, agent_name, opponent_name, games_per_eval, weights_file, eval_count, repo_root, best_tracker, use_loss_function = True):
    """Objective function for scipy (returns negative fitness)."""
    eval_count[0] += 1
    
    win_rate, avg_margin, fitness = evaluate_weights(
        weights, agent_name, opponent_name, games_per_eval, weights_file, repo_root, use_loss_function = use_loss_function
    )
    
    print(f"\nEval {eval_count[0]}:")
    print(f"  Win rate: {win_rate:.3f}")
    print(f"  Avg egg margin: {avg_margin:.2f}")
    print(f"  Fitness: {fitness:.4f}")
    
    # Track and save best weights
    if fitness > best_tracker['fitness']:
        best_tracker['fitness'] = fitness
        best_tracker['weights'] = weights.copy()
        # Save best weights to file
        with open(weights_file, 'w') as f:
            json.dump(weights.tolist(), f, indent=2)
        print(f"  *** NEW BEST! Saved to {weights_file} ***")
    
    return -fitness  # Negative because scipy minimizes

def test_single_game(agent_name, opponent_name, repo_root, use_loss_function=True):
    """Quick test: run 1 game and print results."""
    print(f"\n{'='*60}")
    print("QUICK TEST: Running 1 game")
    print(f"{'='*60}\n")
    
    evaluator = StateEvaluator() if use_loss_function else None
    
    try:
        print(f"Running game: {agent_name} vs {opponent_name}...")
        winner, eggs_a, eggs_b, output = run_game(agent_name, opponent_name, repo_root)
        
        print(f"\n✓ Game completed!")
        print(f"  Winner: {winner}")
        print(f"  Final score: A={eggs_a}, B={eggs_b}")
        print(f"  Margin: {eggs_a - eggs_b}")
        
        if use_loss_function and evaluator:
            quality = evaluator.evaluate(winner, eggs_a, eggs_b, output)
            print(f"  Quality score: {quality:.3f}")
            print(f"\n✓ Loss function integration working!")
        else:
            print(f"\n✓ Game ran successfully (loss function disabled)")
        
        print(f"{'='*60}\n")
        
    except Exception as e:
        print(f"\n✗ Test failed with error:")
        print(f"  {e}")
        import traceback
        traceback.print_exc()

def main():
    parser = argparse.ArgumentParser(description="Train Bryce Leng Huff's weights")
    parser.add_argument(
        "--games",
        type=int,
        default=30,
        help="Number of games to play per evaluation (default: 30)"
    )
    parser.add_argument(
        "--maxiter",
        type=int,
        default=50,
        help="Maximum number of generations (default: 50)"
    )
    parser.add_argument(
        "--popsize",
        type=int,
        default=10,
        help="Population size multiplier (default: 10)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--opponent",
        type=str,
        default="Shayla",
        help="Opponent agent name (default: Shayla)"
    )
    parser.add_argument(
        "--no-loss-function",
        action="store_true",
        help="Disable loss function, use original fitness calculation"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run quick test with just 1 game (no training)"
    )
    
    args = parser.parse_args()
    
    # Path setup
    script_dir = Path(__file__).parent
    repo_root = script_dir.parent.parent  # Go up from Bryce Leng Huff -> 3600-agents -> root
    agent_name = "Bryce Leng Huff"
    weights_file = script_dir / "best_weights.json"

    # Quick test mode
    if args.test:
        test_single_game(agent_name, args.opponent, repo_root, use_loss_function=not args.no_loss_function)
        return
    
    # Define bounds for each weight
    bounds = [
        (0, 100),      # mobility_diff
        (0, 150),      # territory_diff
        (0, 1000),     # self_eggs
        (-1000, 0),    # enemy_eggs
        (0, 500),      # egg_diff
        (-50, 100),    # accessible_eggs_diff
        (0, 100),      # egg_potential_next
        (-5, 0),       # egg_density
        (0, 100),      # self_corners_available
        (-100, 0),     # enemy_corners_available
        (0, 100),      # turds_left
        (-200, 0),     # self_danger
    ]
    
    print(f"Training configuration:")
    print(f"  Agent: {agent_name}")
    print(f"  Opponent: {args.opponent}")
    print(f"  Games per evaluation: {args.games}")
    print(f"  Max generations: {args.maxiter}")
    print(f"  Population size: {args.popsize}")
    print(f"  Loss function: {'Enabled' if not args.no_loss_function else 'Disabled'}")
    print()
    
    eval_count = [0]  # Mutable counter for closure
    best_tracker = {'fitness': -np.inf, 'weights': None}  # Track best across all evals
    
    result = differential_evolution(
        lambda w: objective(w, agent_name, args.opponent, args.games, weights_file, eval_count, repo_root, best_tracker),
        bounds,
        maxiter=args.maxiter,
        popsize=args.popsize,
        workers=1,
        seed=args.seed,
        disp=True,
        polish=False,
    )
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Best fitness: {-result.fun:.4f}")
    print(f"Best weights saved to: {weights_file}")
    print(f"\nOptimized weights:")
    for i, w in enumerate(result.x):
        print(f"  [{i}] {w:.4f}")


if __name__ == "__main__":
    main()
