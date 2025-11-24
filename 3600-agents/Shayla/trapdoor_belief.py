import numpy as np
from game.game_map import prob_hear, prob_feel


class TrapdoorBelief:
    """
    Maintains probabilistic beliefs about trapdoor locations using Bayesian inference.
    
    The game has 2 trapdoors:
    - Trapdoor A: on even-parity squares (x+y is even)
    - Trapdoor B: on odd-parity squares (x+y is odd)
    """
    
    def __init__(self, map_size=8):
        self.map_size = map_size
        self.trap_A_found = False
        self.trap_B_found = False

        # create weight map for trapdoors
        weights = np.zeros((map_size, map_size))
        weights[2 : map_size - 2, 2 : map_size - 2] = 1.0
        weights[3 : map_size - 3, 3 : map_size - 3] = 2.0

        # seperate trapdoors by parity with boolean masks 
        y, x = np.indices((map_size, map_size))
        even_mask = (x + y) % 2 == 0
        odd_mask = ~even_mask
        trap_A_belief = weights * even_mask
        trap_B_belief = weights * odd_mask

        # normalize belief maps
        self.trap_A_belief = trap_A_belief / np.sum(trap_A_belief)
        self.trap_B_belief = trap_B_belief / np.sum(trap_B_belief)

    def update(self, current_location, sensors):
        """
        Update beliefs based on sensor readings using Bayesian inference.
        
        Args:
            current_location: (x, y) tuple of current position
            sensors: [(heard_A, felt_A), (heard_B, felt_B)]
        """
        sensor_A, sensor_B = sensors
        if not self.trap_A_found:
            self.trap_A_belief = self._bayes_update(self.trap_A_belief, current_location, sensor_A)
        if not self.trap_B_found:
            self.trap_B_belief = self._bayes_update(self.trap_B_belief, current_location, sensor_B)

    def _bayes_update(self, prior, current_location, sensor_data):
        """
        Apply Bayesian update: P(trap at X | sensor) ∝ P(sensor | trap at X) * P(trap at X)
        
        Args:
            prior: Current probability distribution
            current_location: Current (x, y) position
            sensor_data: (heard, felt) tuple for this trapdoor
            
        Returns:
            Updated belief distribution
        """
        heard, felt = sensor_data
        x, y = current_location
        posterior = np.zeros_like(prior)
        
        # calculate likelihoods for each square
        for i in range(self.map_size):
            for j in range(self.map_size):
                if prior[i, j] == 0:
                    continue
                
                # find distance to player
                dx = abs(j - x)
                dy = abs(i - y)
                
                # get sensor probs for this distance
                p_hear = prob_hear(dx, dy)
                p_feel = prob_feel(dx, dy)
                
                # calculate likelihood of our sensor reading
                lh_hear = p_hear if heard else (1.0 - p_hear)
                lh_feel = p_feel if felt else (1.0 - p_feel)
                likelihood = lh_hear * lh_feel

                # bayes rule
                posterior[i, j] = prior[i, j] * likelihood

        total = posterior.sum()
        # debug check
        if total == 0:
            raise ValueError("posterior sum is zero!!!!")
        posterior /= posterior.sum()
        return posterior

    def get_danger_score(self, location):
        """
        Get combined danger score for a location (sum of both trapdoor probabilities).
        
        Args:
            location: (x, y) tuple
            
        Returns:
            float: probability that a trapdoor is at this location
        """
        x, y = location
        score = 0.0
        score += self.trap_A_belief[y, x]
        score += self.trap_B_belief[y, x]
        return score

    def get_most_likely_location(self, trapdoor):
        """
        Get the most likely location of a trapdoor.
        
        Args:
            trapdoor: 'A' or 'B'
            
        Returns:
            (x, y) tuple of most likely location
        """
        belief = self.trap_A_belief if trapdoor == 'A' else self.trap_B_belief
        y, x = np.unravel_index(np.argmax(belief), belief.shape)
        return (x, y)

    def mark_found(self, location):
        """
        Mark a trapdoor as found when you or the enemy steps on it.
        
        Args:
            location: (x, y) tuple where trapdoor was found
        """
        x, y = location
        if (x + y) % 2 == 0:
            self.trap_A_found = True
            self.trap_A_belief[:] = 0
            self.trap_A_belief[y, x] = 1.0
        else:
            self.trap_B_found = True
            self.trap_B_belief[:] = 0
            self.trap_B_belief[y, x] = 1.0
