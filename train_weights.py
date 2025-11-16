"""
Evolutionary Algorithm to learn optimal weights for Austin's agent.
"""
import numpy as np
import os
import sys
import json
import signal
import subprocess
from datetime import datetime

# Add engine to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'engine'))
from gameplay import play_game

def cleanup_processes():
    """Kill any hanging multiprocessing child processes."""
    try:
        # Get current process
        current_pid = os.getpid()
        # Kill all python multiprocessing children
        subprocess.run(['pkill', '-P', str(current_pid)], 
                      stderr=subprocess.DEVNULL, 
                      stdout=subprocess.DEVNULL)
    except:
        pass

# Evolutionary Algorithm parameters
POPULATION_SIZE = 8   # Smaller population for faster training
GENERATIONS = 10      # Fewer generations for faster training
MUTATION_RATE = 0.25  # Slightly higher for faster exploration
MUTATION_STRENGTH = 0.3
ELITE_SIZE = 2        # Keep top 2
GAMES_PER_EVAL = 2    # 2 games as A, 2 as B = 4 total per individual

# Weight ranges (min, max) for each parameter
WEIGHT_RANGES = {
    'danger_penalty': (100, 2000),
    'egg_reward': (50, 300),
    'turd_reward': (1, 30),
    'distance_bonus': (0.1, 10.0),
}


class Individual:
    """Represents one set of weights."""
    def __init__(self, weights=None):
        if weights is None:
            # Random initialization
            self.weights = {
                'danger_penalty': np.random.uniform(*WEIGHT_RANGES['danger_penalty']),
                'egg_reward': np.random.uniform(*WEIGHT_RANGES['egg_reward']),
                'turd_reward': np.random.uniform(*WEIGHT_RANGES['turd_reward']),
                'distance_bonus': np.random.uniform(*WEIGHT_RANGES['distance_bonus']),
            }
        else:
            self.weights = weights.copy()
        self.fitness = None
    
    def mutate(self):
        """Randomly modify weights."""
        for key in self.weights:
            if np.random.random() < MUTATION_RATE:
                min_val, max_val = WEIGHT_RANGES[key]
                # Add random noise
                noise = np.random.normal(0, MUTATION_STRENGTH * (max_val - min_val))
                self.weights[key] += noise
                # Clip to valid range
                self.weights[key] = np.clip(self.weights[key], min_val, max_val)
    
    def crossover(self, other):
        """Combine with another individual."""
        child_weights = {}
        for key in self.weights:
            # Randomly pick from parent 1 or parent 2
            if np.random.random() < 0.5:
                child_weights[key] = self.weights[key]
            else:
                child_weights[key] = other.weights[key]
        return Individual(child_weights)
    
    def to_dict(self):
        """Convert to dictionary for saving."""
        return {
            'weights': self.weights,
            'fitness': self.fitness
        }


def save_weights_to_file(individual, filename='best_weights.json'):
    """Save weights to agent directory."""
    agent_dir = '3600-agents/Austin'
    filepath = os.path.join(agent_dir, filename)
    with open(filepath, 'w') as f:
        json.dump(individual.to_dict(), f, indent=2)
    # Don't print during training, too noisy
    # print(f"Saved weights to {filepath}")


def load_weights_for_evaluation(weights):
    """Save weights to a temporary file for the agent to load."""
    agent_dir = '3600-agents/Austin'
    filepath = os.path.join(agent_dir, 'current_weights.json')
    with open(filepath, 'w') as f:
        json.dump({'weights': weights, 'fitness': None}, f, indent=2)



def evaluate_individual(individual, verbose=False):
    """Play games and return fitness (avg egg differential)."""
    # Load weights into temporary file for agent to read
    load_weights_for_evaluation(individual.weights)
    
    play_directory = os.path.abspath('3600-agents')
    
    total_egg_diff = 0
    games_played = 0
    
    # Suppress all the game output
    import io
    from contextlib import redirect_stdout, redirect_stderr
    
    for game_num in range(GAMES_PER_EVAL):
        try:
            # Silence all output during games
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                # Play as Player A
                result = play_game(
                    play_directory,
                    play_directory,
                    'Austin',
                    'Yolanda',
                    display_game=False,
                    delay=0.0,
                    clear_screen=False,
                    record=True,  # Must be True to avoid 'Board has no attribute history' error
                    limit_resources=False,  # Don't limit resources (causes issues on macOS)
                )
            
            # Handle both success (5 values) and failure (3 values) cases
            if len(result) == 5:
                final_board, _, _, message_a, message_b = result
            elif len(result) == 3:
                final_board, message_a, message_b = result
            else:
                if verbose:
                    print(f"    Game {game_num+1} (A): Unexpected return format")
                continue
            
            if final_board and not final_board.is_game_over():
                if verbose:
                    print(f"    Game {game_num+1} (A): Game didn't finish")
                continue
            
            if final_board:
                austin_eggs = final_board.chicken_player.get_eggs_laid()
                yolanda_eggs = final_board.chicken_enemy.get_eggs_laid()
                egg_diff = austin_eggs - yolanda_eggs
                total_egg_diff += egg_diff
                games_played += 1
                
                if verbose:
                    print(f"    Game {game_num+1} (A): Austin {austin_eggs} - Yolanda {yolanda_eggs} (diff: {egg_diff:+d})")
            
            # Silence all output during games
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                # Play as Player B
                result = play_game(
                    play_directory,
                    play_directory,
                    'Yolanda',
                    'Austin',
                    display_game=False,
                    delay=0.0,
                    clear_screen=False,
                    record=True,  # Must be True to avoid 'Board has no attribute history' error
                    limit_resources=False,  # Don't limit resources (causes issues on macOS)
                )
            
            # Handle both success (5 values) and failure (3 values) cases
            if len(result) == 5:
                final_board, _, _, message_a, message_b = result
            elif len(result) == 3:
                final_board, message_a, message_b = result
            else:
                if verbose:
                    print(f"    Game {game_num+1} (B): Unexpected return format")
                continue
            
            if final_board and not final_board.is_game_over():
                if verbose:
                    print(f"    Game {game_num+1} (B): Game didn't finish")
                continue
            
            if final_board:
                yolanda_eggs = final_board.chicken_player.get_eggs_laid()
                austin_eggs = final_board.chicken_enemy.get_eggs_laid()
                egg_diff = austin_eggs - yolanda_eggs
                total_egg_diff += egg_diff
                games_played += 1
                
                if verbose:
                    print(f"    Game {game_num+1} (B): Austin {austin_eggs} - Yolanda {yolanda_eggs} (diff: {egg_diff:+d})")
        
        except KeyboardInterrupt:
            print("\n⚠️  Training interrupted by user!")
            raise  # Re-raise to stop the whole training
        except Exception as e:
            if verbose:
                print(f"    Error in game: {e}")
            continue
    
    # Fitness is average egg differential
    if games_played > 0:
        fitness = total_egg_diff / games_played
    else:
        fitness = -100  # Penalty for crashes
    
    individual.fitness = fitness
    
    if verbose:
        print(f"    ✓ Fitness: {fitness:+.2f} over {games_played} games")
    
    return fitness


def evolve():
    """Main evolutionary algorithm loop."""
    print("="*60)
    print("EVOLUTIONARY WEIGHT TRAINING")
    print("="*60)
    print(f"Population: {POPULATION_SIZE}")
    print(f"Generations: {GENERATIONS}")
    print(f"Games per eval: {GAMES_PER_EVAL * 2} (as A and B)")
    print(f"Total games to run: {POPULATION_SIZE * GENERATIONS * GAMES_PER_EVAL * 2}")
    print(f"Weight ranges:")
    for key, (min_val, max_val) in WEIGHT_RANGES.items():
        print(f"  {key}: [{min_val}, {max_val}]")
    print("="*60)
    print()
    
    # Initialize population
    population = [Individual() for _ in range(POPULATION_SIZE)]
    
    best_ever = None
    history = []
    
    try:
        for generation in range(GENERATIONS):
            print(f"\n{'='*60}")
            print(f"GENERATION {generation + 1}/{GENERATIONS}")
            print(f"{'='*60}")
            
            # Evaluate fitness for all individuals
            for i, individual in enumerate(population):
                # Progress bar
                total_evals = POPULATION_SIZE * GENERATIONS
                current_eval = generation * POPULATION_SIZE + (i + 1)
                progress = current_eval / total_evals
                bar_length = 40
                filled = int(bar_length * progress)
                bar = '█' * filled + '░' * (bar_length - filled)
                
                print(f"\n[Individual {i+1}/{POPULATION_SIZE}] [{bar}] {progress*100:.1f}% (Eval {current_eval}/{total_evals})")
                evaluate_individual(individual, verbose=True)
            
            # Sort by fitness (highest first)
            population.sort(key=lambda x: x.fitness, reverse=True)
            
            # Track best ever
            if best_ever is None or population[0].fitness > best_ever.fitness:
                best_ever = Individual(population[0].weights)
                best_ever.fitness = population[0].fitness
                print(f"\n🌟 NEW BEST INDIVIDUAL! Fitness: {best_ever.fitness:+.2f}")
            
            # Print generation stats
            avg_fitness = np.mean([ind.fitness for ind in population])
            print(f"\n{'─'*60}")
            print(f"GENERATION {generation + 1} SUMMARY:")
            print(f"  Best fitness:    {population[0].fitness:+.2f}")
            print(f"  Average fitness: {avg_fitness:+.2f}")
            print(f"  Worst fitness:   {population[-1].fitness:+.2f}")
            print(f"\n  Best weights:")
            for key, val in population[0].weights.items():
                print(f"    {key:20s}: {val:8.2f}")
            print(f"{'─'*60}")
            
            # Save history
            history.append({
                'generation': generation + 1,
                'best_fitness': population[0].fitness,
                'avg_fitness': avg_fitness,
                'worst_fitness': population[-1].fitness,
                'best_weights': population[0].weights.copy()
            })
            
            # Save best so far
            save_weights_to_file(best_ever, 'best_weights.json')
            
            # Create next generation (skip on last generation)
            if generation < GENERATIONS - 1:
                new_population = []
                
                # Elitism: keep best individuals
                for i in range(ELITE_SIZE):
                    new_population.append(Individual(population[i].weights))
                
                # Generate offspring
                while len(new_population) < POPULATION_SIZE:
                    # Tournament selection (pick from top half)
                    parent1 = population[np.random.randint(0, POPULATION_SIZE // 2)]
                    parent2 = population[np.random.randint(0, POPULATION_SIZE // 2)]
                    
                    # Crossover
                    child = parent1.crossover(parent2)
                    
                    # Mutation
                    child.mutate()
                    
                    new_population.append(child)
                
                population = new_population
    
    except KeyboardInterrupt:
        print("\n\n" + "="*60)
        print("⚠️  TRAINING INTERRUPTED BY USER")
        print("="*60)
        print("Cleaning up processes...")
        cleanup_processes()
        
        if best_ever:
            print(f"Best fitness so far: {best_ever.fitness:+.2f}")
            print("\nSaving best weights found so far...")
            save_weights_to_file(best_ever, 'best_weights.json')
            print(f"Saved to: 3600-agents/Austin/best_weights.json")
        print("="*60)
        
        # Exit cleanly
        sys.exit(0)
    
    # Final results
    print("\n" + "="*60)
    print("EVOLUTION COMPLETE!")
    print("="*60)
    print(f"Best fitness achieved: {best_ever.fitness:+.2f}")
    print(f"\nBest weights:")
    for key, val in best_ever.weights.items():
        print(f"  {key:20s}: {val:8.2f}")
    print("="*60)
    
    # Save final results
    save_weights_to_file(best_ever, 'best_weights.json')
    print(f"\n✓ Best weights saved to: 3600-agents/Austin/best_weights.json")
    
    # Save training history
    history_path = '3600-agents/Austin/training_history.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"✓ Training history saved to: {history_path}")
    
    return best_ever, history


if __name__ == '__main__':
    try:
        best_individual, history = evolve()
    except KeyboardInterrupt:
        print("\nExiting...")
        cleanup_processes()
        sys.exit(0)
    finally:
        # Always cleanup on exit
        cleanup_processes()
