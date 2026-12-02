"""NumPy AdamW. Use a separate instance for each independently updated tensor."""
import numpy as np


class AdamW:
    def __init__(self, parameter, weight_decay=1e-4, betas=(0.9, 0.999), eps=1e-8):
        if not np.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if len(betas) != 2 or not all(0 <= b < 1 for b in betas):
            raise ValueError("betas must lie in [0, 1)")
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        self.m = np.zeros_like(parameter)
        self.v = np.zeros_like(parameter)
        self.a = np.empty_like(parameter)  # scratch buffers, so that step allocates no full-size temporaries
        self.b = np.empty_like(parameter)
        self.t = 0
        self.beta1, self.beta2 = betas
        self.weight_decay, self.eps = weight_decay, eps

    def step(self, parameter, gradient, lr):
        """Apply a loss gradient in place; lr may broadcast across model columns.

        Computes, in the same order and so with the same rounding,
            m = beta1 m + (1 - beta1) g,   v = beta2 v + (1 - beta2) g g,
            parameter *= 1 - lr weight_decay,   parameter -= lr m_hat / (sqrt(v_hat) + eps),
        but writes every intermediate into the scratch buffers a and b instead of new arrays."""
        if parameter.shape != self.m.shape or gradient.shape != parameter.shape:
            raise ValueError("parameter and gradient shapes must match optimizer state")
        self.t += 1
        a, b = self.a, self.b
        self.m *= self.beta1
        np.multiply(gradient, 1 - self.beta1, out=a)
        self.m += a
        self.v *= self.beta2
        np.multiply(gradient, 1 - self.beta2, out=a)
        a *= gradient
        self.v += a
        np.divide(self.m, 1 - self.beta1 ** self.t, out=a)  # m_hat
        np.divide(self.v, 1 - self.beta2 ** self.t, out=b)  # v_hat
        parameter *= 1 - lr * self.weight_decay
        a *= lr
        np.sqrt(b, out=b)
        b += self.eps
        a /= b
        parameter -= a
