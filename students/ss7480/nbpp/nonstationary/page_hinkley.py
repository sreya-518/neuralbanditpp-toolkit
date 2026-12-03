"""page-hinkley test for a drop in the mean of the reward stream."""


class PageHinkley:
    """alarm when rewards have run below their own running mean by more than `threshold` in total.

    delta is the slack per round: drops smaller than delta are never flagged.
    """

    def __init__(self, delta: float = 0.02, threshold: float = 50.0, min_rounds: int = 1000):
        self.delta, self.threshold, self.min_rounds = delta, threshold, min_rounds
        self.reset()

    def reset(self) -> None:
        self.n, self.mean, self.cum, self.cum_min = 0, 0.0, 0.0, 0.0

    def step(self, x: float) -> bool:
        self.n += 1
        self.mean += (x - self.mean) / self.n
        # grows while x sits below the mean, shrinks (by delta at least) otherwise
        self.cum += self.mean - x - self.delta
        self.cum_min = min(self.cum_min, self.cum)
        return self.n >= self.min_rounds and self.cum - self.cum_min > self.threshold
