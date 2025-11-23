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
        """
        Initialize trapdoor belief tracker.
        
        Args:
            map_size (int): Size of the game board. Defaults to 8.
        """
        self.map_size = map_size
        self.trap_A_found = False
        self.trap_B_found = False

        # create initial weight map for trapdoors
        weights = np.zeros((map_size, map_size))
        weights[2 : map_size - 2, 2 : map_size - 2] = 1.0
        weights[3 : map_size - 3, 3 : map_size - 3] = 2.0

        # seperate trapdoors by parity with boolean masks 
        y, x = np.indices((map_size, map_size))
        even_mask = (x + y) % 2 == 0
        odd_mask = ~even_mask
        trap_A_belief = weights * even_mask
        trap_B_belief = weights * odd_mask

        # normalize initial belief maps
        self.trap_A_belief = trap_A_belief / np.sum(trap_A_belief)
        self.trap_B_belief = trap_B_belief / np.sum(trap_B_belief)

        # calculate the maximum entropy
        support_A = np.count_nonzero(self.trap_A_belief)
        support_B = np.count_nonzero(self.trap_B_belief)
        self.max_entropy = np.log(support_A) + np.log(support_B)

    def update(self, location, sensors):
        """
        Update beliefs based on current location's sensor readings using Bayesian inference.
        
        Args:
            location (tuple): (x, y) tuple of chicken's current position.
            sensors (list): [(heard_A, felt_A), (heard_B, felt_B)] sensor readings for both trapdoors.
        """
        sensor_A, sensor_B = sensors

        # skip expensive bayes updates if already found
        if not self.trap_A_found:
            self.trap_A_belief = self._bayes_update(self.trap_A_belief, location, sensor_A)
        if not self.trap_B_found:
            self.trap_B_belief = self._bayes_update(self.trap_B_belief, location, sensor_B)

    def _bayes_update(self, prior, location, sensor):
        """
        Apply Bayesian update: P(trap at X | sensor) = P(sensor | trap at X) * P(trap at X) / P(sensor)
        
        Args:
            prior (np.ndarray): Current probability distribution.
            location (tuple): Current (x, y) position.
            sensor (tuple): (heard, felt) tuple for this trapdoor.
            
        Returns:
            np.ndarray: Updated belief distribution.
        """
        heard, felt = sensor
        x, y = location
        posterior = np.zeros_like(prior)
        
        # calculate unnormalized posteriors for each square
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
                likelihood = (p_hear if heard else (1.0 - p_hear)) * (p_feel if felt else (1.0 - p_feel))

                # bayes rule
                posterior[i, j] = prior[i, j] * likelihood

        # normalize posterior beliefs
        total = posterior.sum()
        # debug check
        if total == 0:
            raise ValueError("posterior sum is zero!!!!")
        posterior /= posterior.sum()
        return posterior
    
    def mark_found(self, location):
        """
        Mark trapdoor's location with 100% confidence once found.
        
        Args:
            location (tuple): (x, y) tuple where trapdoor was found.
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

    def predict_trapdoors(self):
        """
        Predict the most likely locations for both trapdoors.
            
        Returns:
            tuple: ((xA, yA), (xB, yB)) tuple of most likely locations.
        """
        shape = self.trap_A_belief.shape
        yA, xA = np.unravel_index(np.argmax(self.trap_A_belief), shape)
        yB, xB = np.unravel_index(np.argmax(self.trap_B_belief), shape)
        return (xA, yA), (xB, yB)
    
    def get_trap_prob(self, location):
        """
        Get raw probability of a trapdoor at a location (sum of both trapdoor probabilities).
        
        Args:
            location (tuple): (x, y) tuple.
            
        Returns:
            float: Probability that a trapdoor is at this location.
        """
        x, y = location
        prob = self.trap_A_belief[y, x] + self.trap_B_belief[y, x]
        return prob
    
    def get_danger(self, location):
        """
        Get trapdoor danger at a location, scaled by certainty.
        High certainty (low entropy) → amplify danger (trust our beliefs).
        Low certainty (high entropy) → use raw probability.
        
        Maximum danger is when prob=1.0 and entropy=0 (known trap location).
        
        Args:
            location (tuple): (x, y) tuple.
            
        Returns:
            float: Danger score scaled by certainty.
        """
        x, y = location
        H_A, H_B = self.entropy(normalize=True)
        prob_A = self.trap_A_belief[y, x]
        prob_B = self.trap_B_belief[y, x]
        danger = prob_A * (2.0 - H_A) + prob_B * (2.0 - H_B)
        return danger
    
    def entropy(self, normalize=False):
        """
        Get entropy for each trapdoor belief map.
        
        Args:
            normalize (bool): whether or not to normalize the entropy
            
        Returns:
            tuple: (H_A, H_B) tuple of entropies for each trapdoor belief map
        """
        eps = 1e-12
        H_A = -(self.trap_A_belief * np.log(self.trap_A_belief + eps)).sum()
        H_B = -(self.trap_B_belief * np.log(self.trap_B_belief + eps)).sum()
        if normalize:
            H_A /= self.max_entropy
            H_B /= self.max_entropy
        return H_A, H_B
