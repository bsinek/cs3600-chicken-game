'''
Loss evaluation for agent
Scores game quality based on decisions made and current state of the board, not
    jut outcomes
'''

import numpy as np
import re

class StateEvaluator:
    '''
    evaluate quality of game based on the current state and decisions made
    '''

    def evaluate(self, winner, eggs_a, eggs_b, output=None):
        '''
        evaluates the quality of the game based on final outcome AND how well the agent
        controlled the board throughout the game

        Args:
            winner (str): 'A' we won, 'B' we lost, 'TIE'
            eggs_a (int): final eggs for our agent
            eggs_b (int): final eggs for our opp
            game_history (list, optional): list fo board states throughout the game

        Returns:
            float: quality score (0.0 to 1.5)
                - 0.0-0.5: bad play (lost badly, poor decisions)
                - 0.5: neutral (lost close or tied)
                - 0.5-1.0: decent (won close/competitive loss w good decisions)
                - 1.0-1.5: fantastic (won w strong decision making)
            
            '''
        if isinstance(output, str): 
            game_history = self.extract_game_states(output)
        else:
            game_history = None

        egg_margin = eggs_a - eggs_b

        outcome_score = 0.0

        # outcome score - always calculate

        if winner == "A":
            # larger egg margin = more skilled game play, reward more
            outcome_score = 1.0 + (egg_margin/100)
        elif winner == "B":
            # ranges from 0 - .9
            # worse margin = lower score
            outcome_score = max(0.0, 1.0 + (egg_margin/100.00))
        else:
            outcome_score = 0.5

        # state eval score (how well played over time)
        state_score = 0.0

        if game_history is not None and len(game_history) > 0:
            state_score = self.evaluate_game_history(game_history)
        else:
            state_score = 0.5

        # combine scores
        # prioritize winning, but reward good decision making

        if winner == "A":
            # we won, outcome most important
            quality = 0.7 * outcome_score + 0.3 * state_score
        else:
            #we lost, include game play more
            quality = 0.4 * outcome_score + 0.6 * state_score

        return quality
    
    def evaluate_game_history(self, game_history):
        '''
        at each board state we evaluate 4 factors:
            - territory control (how of the board do we have access to )
            - accessible eggs (how many spots can we still lay eggs on still)
            - current egg lead (how many eggs are we currently ahead by)
            - mobility (how many spaces can we still move to? What are our future options)
            
        Args:
             game_history (list): list of dicts from extract_game_states
        Returns:
            float: state store 0.0-1.0
        '''

        if len(game_history) < 2:
            # trivial
            return 0.5
        
        try:
            # get position metrics ( ) for each board state
            position_scores = []

            for snapshot in game_history:
                margin = snapshot['eggs_a'] - snapshot['eggs_b']

                # normalize: -31 to 31 -> 0.0 to 1.0
                # based on 64 spots w each chicken taking half and 1 being a trapdoor
                score = (margin + 31.0) / 62.0
                score = np.clip(score, 0.0, 1.0)

                position_scores.append(score)
            
            position_scores = np.array(position_scores)

            # did we improve our position over time?

            improvements = np.diff(position_scores)

            # count moves in right direction
            pos_improvement = np.sum(improvements > 0.02) # improved for the better
            neg_improvements = np.sum(improvements < -.02) # slide backwards in progress
            total_moves = len(improvements)

            if total_moves == 0:
                improvement_ratio = 0.5
            else:
                improvement_ratio = pos_improvement / total_moves
                backslide_penalty = neg_improvements / total_moves
                improvement_ratio = improvement_ratio - (0.5 * backslide_penalty)
                improvement_ratio = np.clip(improvement_ratio, 0.0, 1.0)
            
            # how consistent were we?

            #std dev of position scores -> lower variance = more consistent = better
            pos_variance = np.std(position_scores)
            # normalize 
            consistency_score = 1.0 - min(pos_variance, 0.5) / 0.5

            #combine improvement and consistency

            gameplay_score = 0.6 * improvement_ratio + 0.4 * consistency_score

            return np.clip(gameplay_score, 0.0, 1.0)
        
        except Exception as e:
            print(f"gameplay evaluation faild: {e}")
            return 0.5

    def extract_game_states(self, output):
        '''
        extract all board state snapshots from game output string
        
        finds all occurences of 'EGGS A:XX B:YY" and extracts:
            - egg counts at each turn
            - turn number
            '''
        snapshots = []

        egg_matches = re.finditer(r'EGGS\s+A:\s*(\d+)\s+B:\s*(\d+)', output)

        turn = 0

        for match in egg_matches:
            eggs_a = int(match.group(1))
            eggs_b = int(match.group(2))

            snapshot = {'turn': turn,
                        'eggs_a': eggs_a,
                        'eggs_b': eggs_b,
                        }
        
            snapshots.append(snapshot)
            turn += 1

        return snapshots

def create_evaluator():
    return StateEvaluator()


        




