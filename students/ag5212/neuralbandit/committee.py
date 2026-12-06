"""Committee scoring: scores every member of an ensemble on one row in a single pass.

CommitteeScorer scores every member of the NB2 committee on one row and returns
a (members, classes) matrix. Members that share a hidden size are scored together
in one einsum.

How it stays in sync with training: the scorer stacks each group's weights into
one array, then points each member's W1/W2 at a slice (a view) of that array.
NB1's train() updates weights in place (self.W1[action] += ...), so every update
shows up in the stacked arrays automatically. Never reassign member.W1 or
member.W2 to a new array after building the scorer, or the link breaks.

Build the scorer inside each worker process, after constructing the agent:
pickling a view copies it, which would also break the link.

Assumes each member has W1 of shape (K, C, D) and W2 of shape (K, C), no biases,
sigmoid hidden and output layers, as in the reproduction's NeuralBandit1.
(NeuralBandit1 in bandit.py has exactly this layout.)
"""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class CommitteeScorer:
    def __init__(self, members):
        self.members = members
        self.M = len(members)
        self.K = members[0].W1.shape[0]
        self.groups = []  # (member indices, W1 stack (g, K, C, D), W2 stack (g, K, C))

        for C in sorted({m.W1.shape[1] for m in members}):
            idx = np.array([i for i, m in enumerate(members) if m.W1.shape[1] == C])
            W1 = np.stack([members[i].W1 for i in idx]).astype(np.float64)
            W2 = np.stack([members[i].W2 for i in idx]).astype(np.float64)
            for j, i in enumerate(idx):
                members[i].W1 = W1[j]  # view into the stack, not a copy
                members[i].W2 = W2[j]
            self.groups.append((idx, W1, W2))

    def scores(self, x, return_hidden=False):
        """Score every member on one row.

        x: float array of shape (D,). Cast X to float once, up front; a uint8 row
           works but gets converted on every call.
        Returns S of shape (M, K): S[k, a] = member k's output for class a.
        If return_hidden, also returns H, a list where H[k] is member k's hidden
        activations, shape (K, C_k), for reuse by train_cached().
        """
        S = np.empty((self.M, self.K))
        H = [None] * self.M if return_hidden else None
        for idx, W1, W2 in self.groups:
            hid = sigmoid(np.einsum("gkcd,d->gkc", W1, x))  # (g, K, C)
            out = sigmoid(np.einsum("gkc,gkc->gk", W2, hid))  # (g, K)
            S[idx] = out
            if return_hidden:
                for j, i in enumerate(idx):
                    H[i] = hid[j]
        return (S, H) if return_hidden else S


def summarize(S):
    """Per-class committee statistics, each of shape (K,).

    mean:  average output (the committee's estimate)
    std:   spread across members (the UCB bonus signal)
    votes: fraction of members whose argmax is each class
           (= P(class) under ensemble TS with a uniformly drawn member)
    """
    mean = S.mean(axis=0)
    std = S.std(axis=0)
    votes = np.bincount(S.argmax(axis=1), minlength=S.shape[1]) / S.shape[0]
    return mean, std, votes


def train_cached(member, x, action, reward, h, o, step, loss="mse"):
    """NB1's update for one class's network, reusing the forward pass from scoring.

    h: member's hidden activations for `action`, shape (C,)  -> H[k][action]
    o: member's output for `action`                          -> S[k, action]
    step: the full step size; the update rule (A, C capped, E) is chosen by the caller.

    Only valid if the member's weights have not changed since the row was scored.
    That holds with instant feedback; with delayed feedback, recompute h and o.

    loss: "mse" (NB1's squared error: error signal (r - o) * o(1 - o)) or
          "ce" (cross-entropy with a sigmoid output: error signal (r - o); no o(1 - o)
          factor, so a network whose output is stuck near 0 or 1 still gets a full step).
    """
    d_out = (reward - o) * o * (1 - o) if loss == "mse" else (reward - o)
    d_hid = d_out * member.W2[action] * h * (1 - h)  # uses W2 before it is updated
    member.W2[action] += step * d_out * h
    member.W1[action] += step * np.outer(d_hid, x)


# ---------------------------------------------------------------------------
# Self-checks (run by tests/test_reproducibility.py).
# ---------------------------------------------------------------------------
def check_scores(agent, X, n_rows=5, seed=0):
    """Check 1: row k of S matches member k scored on its own."""
    scorer = CommitteeScorer(agent.models)
    rng = np.random.default_rng(seed)
    for t in rng.integers(0, len(X), n_rows):
        x = X[t].astype(np.float64)
        S = scorer.scores(x)
        for k, m in enumerate(agent.models):
            ref = np.array([m.score(x, a) for a in range(scorer.K)])
            assert np.allclose(S[k], ref), f"row {t}, member {k} differs"
    print("scores match members")
    return scorer


def check_views(scorer, X, seed=0):
    """Check 2: a training step on a member is seen by the scorer."""
    rng = np.random.default_rng(seed)
    x = X[rng.integers(len(X))].astype(np.float64)
    k, a = 0, 0
    S, H = scorer.scores(x, return_hidden=True)
    train_cached(scorer.members[k], x, a, 1.0, H[k][a], S[k, a], step=1.0)
    S_after = scorer.scores(x)
    assert S_after[k, a] != S[k, a], "update not visible: link to stacked weights is broken"
    assert np.isclose(S_after[k, a], scorer.members[k].score(x, a))
    print("training updates are visible to the scorer")