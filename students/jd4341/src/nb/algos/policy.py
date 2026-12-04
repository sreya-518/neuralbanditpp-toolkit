"""gamma-greedy arm choice shared by Banditron and NeuralBandit."""


def egreedy(rng, greedy, n_arms, gamma):
    """Play the greedy arm w.p. 1 - gamma, else a uniform arm; return (arm, P_t(arm))."""
    arm = int(rng.integers(n_arms)) if rng.random() < gamma else greedy
    return arm, (1 - gamma) * (arm == greedy) + gamma / n_arms
