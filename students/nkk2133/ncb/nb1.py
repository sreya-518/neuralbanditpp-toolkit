import numpy as np

def sigmoid(z):
    return 1 / (1.0 + np.exp(-z))

class NB1:
    def __init__(self, K=7, H=25, D=94, lr=0.1, gamma=0.005, act="sigmoid", seed=67, iw=True, loss="mse", opt="sgd", adam_b1 = 0.9, adam_b2 = 0.999, adam_eps = 1e-8):
        self.K = K
        self.lr = lr
        self.gamma = gamma
        self.act = act
        self.iw = iw
        self.loss = loss
        self.opt = opt
        self.rng = np.random.default_rng(seed)
        self.W1 = self.rng.uniform(-0.5, 0.5, (K, H, D))
        self.W2 = self.rng.uniform(-0.5, 0.5, (K, H))
        if opt == "adam":
            self.adam_b1 = adam_b1
            self.adam_b2 = adam_b2
            self.adam_eps = adam_eps
            self.m_W1 = np.zeros_like(self.W1)
            self.v_W1 = np.zeros_like(self.W1)
            self.m_W2 = np.zeros_like(self.W2)
            self.v_W2 = np.zeros_like(self.W2)
            self.steps = np.zeros(K)

    def hidden(self, pre_activation):
        if self.act == "sigmoid":
            h = sigmoid(pre_activation)
            return h, h * (1 - h)
        else:
            return np.where(pre_activation > 0, pre_activation, 0.01*pre_activation), np.where(pre_activation > 0, 1.0, 0.01)

    def predict(self, x_idx):
        self.x = x_idx
        self.pre_activation = self.W1[:, :, x_idx].sum(axis=-1)
        self.h, self.deriv_h = self.hidden(self.pre_activation)
        self.y = sigmoid((self.W2 * self.h).sum(axis=-1))
        return self.y

    def choose(self):
        greedy_idx = int(self.y.argmax())
        arm = greedy_idx
        if self.rng.random() < self.gamma:
            arm = self.rng.integers(self.K)
        self.propensity = self.gamma / self.K + (1 - self.gamma) * (arm  == greedy_idx)
        return arm

    def select(self, x_idx):
        self.predict(x_idx)
        arm = self.choose()
        return arm

    def update(self, arm, reward):
        pred = self.y[arm]
        if self.loss == "mse":
            grad = (pred - reward) * pred * (1-pred)
        else:
            grad = pred - reward
        
        if self.iw:
            grad *= 1.0 / self.propensity 
        deriv_preactivation = grad * self.W2[arm] * self.deriv_h[arm]
        grad_W2 = grad * self.h[arm]
        grad_W1 = deriv_preactivation[:, None]
        if self.opt == "sgd":
            self.W2[arm] -= self.lr * grad_W2
            self.W1[arm][:, self.x] -= self.lr * grad_W1
        elif self.opt == "adam":
            self.adam(arm, grad_W2, grad_W1)

    def adam(self, arm, grad_W2, grad_W1):
        self.steps[arm] += 1
        c1, c2 = 1 - self.adam_b1 ** self.steps[arm], 1-self.adam_b2 ** self.steps[arm]

        self.m_W2[arm] = self.adam_b1 * self.m_W2[arm] + (1 - self.adam_b1) * grad_W2
        self.v_W2[arm] = self.adam_b2 * self.v_W2[arm] + (1 - self.adam_b2) * (grad_W2 ** 2)
        self.W2[arm] -= self.lr * (self.m_W2[arm] / c1) / (np.sqrt(self.v_W2[arm] / c2) + self.adam_eps)

        x = self.x
        m = self.adam_b1 * self.m_W1[arm][:, x] + (1 - self.adam_b1) * grad_W1
        v = self.adam_b2 * self.v_W1[arm][:, x] + (1 - self.adam_b2) * (grad_W1 ** 2)
        self.m_W1[arm][:, x] = m
        self.v_W1[arm][:, x] = v
        self.W1[arm][:, x] -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.adam_eps)