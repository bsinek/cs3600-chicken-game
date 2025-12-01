import os
import pathlib
import sys
import io

from gameplay import play_game


def main():
    if len(sys.argv) != 4:
        print(f"Usage: python3 {sys.argv[0]} <opponent_name> <your_bot_name> <trials>")
        sys.exit(1)

    top_level = pathlib.Path(__file__).parent.parent.resolve()
    play_directory = os.path.join(top_level, "3600-agents")

    opponent_name = sys.argv[1]
    bot_name = sys.argv[2]
    trials = int(sys.argv[3])

    wins = 0
    total_margin = 0
    total_time = 0.0
    initial_time = 360.0

    # Redirect at OS level to suppress subprocess output
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    original_stdout_fd = os.dup(1)
    original_stderr_fd = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    
    for i in range(trials):
        # Suppress output
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()
        
        final_board, trapdoors, spawns, err_a, err_b = play_game(
            play_directory,
            play_directory,
            opponent_name,
            bot_name,
            display_game=False,
            delay=0.0,
            clear_screen=False,
            record=True,
            limit_resources=False,
        )
        
        # Restore output
        os.dup2(original_stdout_fd, 1)
        os.dup2(original_stderr_fd, 2)
        sys.stdout = original_stdout
        sys.stderr = original_stderr

        # Calculate stats from your bot's perspective (bot is player B / second arg)
        # Use even_chicken to determine which chicken is which (0 = player A, 1 = player B)
        if final_board.chicken_player.is_player_a():
            # chicken_player is opponent (A), chicken_enemy is bot (B)
            eggs_bot = final_board.chicken_enemy.get_eggs_laid()
            eggs_opponent = final_board.chicken_player.get_eggs_laid()
            time_remaining_bot = final_board.enemy_time
        else:
            # chicken_player is bot (B), chicken_enemy is opponent (A)
            eggs_bot = final_board.chicken_player.get_eggs_laid()
            eggs_opponent = final_board.chicken_enemy.get_eggs_laid()
            time_remaining_bot = final_board.player_time
        
        time_used = initial_time - time_remaining_bot
        total_time += time_used
        
        egg_margin = eggs_bot - eggs_opponent
        total_margin += egg_margin
        
        if egg_margin > 0:
            wins += 1
        
        # Progress bar
        progress = (i + 1) / trials
        bar_length = 40
        filled = int(bar_length * progress)
        bar = '█' * filled + '░' * (bar_length - filled)
        print(f'\r[{bar}] {i+1}/{trials} games', end='', flush=True)
    
    # Cleanup
    os.close(devnull)
    os.close(original_stdout_fd)
    os.close(original_stderr_fd)
    
    print()  # New line after progress bar
    win_rate = wins / trials
    avg_margin = total_margin / trials
    avg_time = total_time / trials
    
    print(f"Win Rate ({bot_name}): {win_rate:.2%}")
    print(f"Average Egg Margin ({bot_name}): {avg_margin:.2f}")
    print(f"Average Time Used ({bot_name}): {avg_time:.2f}s")


if __name__ == "__main__":
    main()
