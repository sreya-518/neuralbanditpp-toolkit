"""NeuralBandit committee kernels (Allesiardo, Feraud & Bouneffouf, 2014) and our extension.

One numba kernel runs every committee variant, so all methods share the exact same
networks, initialisation, data stream and update code. Only the flags differ:

    NeuralBandit1  : M = 1,  select = SELECT_GLOBAL_EXP3
    NeuralBandit2  : M > 1,  select = SELECT_GLOBAL_EXP3,  weights = WEIGHTS_EXP3
    NeuralBandit3  : M > 1,  select = SELECT_ARM_EXP3,     weights = WEIGHTS_EXP3
    DisCo / DisCo+S: M > 1,  select = SELECT_DISAGREE,     weights = WEIGHTS_HEDGE
    NeuralUCB      : separate kernel run_neuralucb (one network per action)

Contexts are passed in sparse form (idx, val): row r has active input indices
idx[r, :] with values val[r, :]. Dense embeddings use idx = arange(d).

Rewards are read from a table R[s, r, k] (segment s, data row r, action k), which lets
one kernel simulate the paper's class-swap drift and our price / quality drifts.
"""
import math

import numpy as np
from numba import njit

SELECT_GLOBAL_EXP3 = 0  # NB1 / NB2: EXP3 picks one model, that model picks the action
SELECT_ARM_EXP3 = 1     # NB3: one EXP3 per action picks the model that scores that action
SELECT_DISAGREE = 2     # DisCo: committee mean + beta * committee disagreement

WEIGHTS_EXP3 = 0   # paper: bandit feedback, only the model that was used is rewarded
WEIGHTS_HEDGE = 1  # DisCo: every member predicted the played arm -> full-information Hedge


@njit(cache=True)
def _sigmoid(z):
    if z >= 0.0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


@njit(cache=True, fastmath=True)
def _forward(W1, W2, m, k, C, idx_row, val_row, h_out):
    """Output of network (model m, action k); hidden activations written to h_out.
    Loop order (input row outer, hidden unit inner) keeps memory access contiguous."""
    nnz = idx_row.shape[0]
    for c in range(C):
        h_out[c] = 0.0
    for j in range(nnz):
        v = val_row[j]
        i = idx_row[j]
        for c in range(C):
            h_out[c] += v * W1[m, k, i, c]
    z_out = 0.0
    for c in range(C):
        h = 1.0 / (1.0 + math.exp(-h_out[c]))
        h_out[c] = h
        z_out += h * W2[m, k, c]
    return _sigmoid(z_out)


@njit(cache=True, fastmath=True)
def _backward(W1, W2, m, k, C, idx_row, val_row, h, out, y, step):
    """One SGD step on the squared error 0.5 (out - y)^2 (sigmoid hidden + output)."""
    nnz = idx_row.shape[0]
    d_out = (out - y) * out * (1.0 - out)
    g = np.empty(C)
    for c in range(C):
        hc = h[c]
        g[c] = step * d_out * W2[m, k, c] * hc * (1.0 - hc)
        W2[m, k, c] -= step * d_out * hc
    for j in range(nnz):
        v = val_row[j]
        i = idx_row[j]
        for c in range(C):
            W1[m, k, i, c] -= g[c] * v


@njit(cache=True)
def _softmax_logw(logw_row, out):
    mx = logw_row[0]
    for i in range(1, logw_row.shape[0]):
        if logw_row[i] > mx:
            mx = logw_row[i]
    s = 0.0
    for i in range(logw_row.shape[0]):
        out[i] = math.exp(logw_row[i] - mx)
        s += out[i]
    for i in range(logw_row.shape[0]):
        out[i] /= s


@njit(cache=True)
def _sample(p, u):
    acc = 0.0
    for i in range(p.shape[0]):
        acc += p[i]
        if u < acc:
            return i
    return p.shape[0] - 1


@njit(cache=True)
def run_committee(idx, val, R, rows, seg, active_from,
                  W1, W2, Cs, lrs,
                  select, weights, gamma, gamma_model, beta, eta, discount,
                  ips, ips_clip, bootstrap, count_c, count_discount, seed):
    """Run one committee bandit over the stream.

    rows[t]        data row shown at step t
    seg[t]         reward segment at step t (drift)
    active_from[k] first step at which action k exists (new LLM launches); 0 = always
    W1 (M,K,D,Cmax), W2 (M,K,Cmax): network weights (modified in place)
    Cs[m], lrs[m]  hidden size and learning rate of committee member m
    ips            1 = paper's importance-weighted update (1/P_t(k)) as in Algorithm 1,
                   2 = literal Eq. (1): update only if the played action is the greedy one,
                   0 = plain SGD
    ips_clip       maximum importance weight (<= 0 means no clipping, i.e. the paper)
    bootstrap      1 = Poisson(1) online-bootstrap weight per member per update
    count_c        DisCo+S: weight of the staleness bonus c * sqrt(log(tau) / n_k), where
                   n_k is a discounted count of how often action k was played (0 = off)
    count_discount per-step discount of those counts (memory ~ 1 / (1 - discount) steps)

    Returns rewards[t], actions[t], disagreement[t] (std of member predictions on the
    chosen arm) and the top committee weight[t] (how concentrated the selector is).
    """
    np.random.seed(seed)
    T = rows.shape[0]
    M = W1.shape[0]
    K = W1.shape[1]
    Cmax = W1.shape[3]

    A = 1 if select == SELECT_GLOBAL_EXP3 else K  # number of model selectors
    logw = np.zeros((A, M))
    pm = np.zeros(M)

    H = np.zeros((M, K, Cmax))
    F = np.zeros((M, K))           # predictions of every member for every action
    score = np.zeros(K)
    P = np.zeros(K)
    Pm = np.zeros((M, K))          # per-member exploration distribution (NB2 / IPS)
    chosen_m = np.zeros(K, dtype=np.int64)
    ncount = np.zeros(K)           # discounted play counts (DisCo+S)

    rewards = np.zeros(T, dtype=np.float32)
    actions = np.zeros(T, dtype=np.int16)
    disagree = np.zeros(T, dtype=np.float32)
    topw = np.zeros(T, dtype=np.float32)

    for t in range(T):
        r = rows[t]
        s = seg[t]
        idx_row = idx[r]
        val_row = val[r]

        n_active = 0
        for k in range(K):
            if active_from[k] <= t:
                n_active += 1

        # ---- forward pass of every member for every available action
        for m in range(M):
            for k in range(K):
                if active_from[k] <= t:
                    F[m, k] = _forward(W1, W2, m, k, Cs[m], idx_row, val_row, H[m, k])
                else:
                    F[m, k] = -1.0

        # ---- per-member greedy action and epsilon-greedy distribution (eq. P_t(k))
        for m in range(M):
            best = -1
            bv = -1e9
            for k in range(K):
                if active_from[k] <= t and F[m, k] > bv:
                    bv = F[m, k]
                    best = k
            for k in range(K):
                if active_from[k] <= t:
                    Pm[m, k] = gamma / n_active
                else:
                    Pm[m, k] = 0.0
            Pm[m, best] += 1.0 - gamma

        m_used = 0
        if select == SELECT_GLOBAL_EXP3:
            # EXP3 over models, eq. (2)
            _softmax_logw(logw[0], pm)
            for m in range(M):
                pm[m] = (1.0 - gamma_model) * pm[m] + gamma_model / M
            m_used = _sample(pm, np.random.random())
            for k in range(K):
                P[k] = Pm[m_used, k]
            topw[t] = pm.max()
        else:
            for k in range(K):
                if active_from[k] > t:
                    score[k] = -1e9
                    continue
                _softmax_logw(logw[k], pm)
                if select == SELECT_ARM_EXP3:
                    for m in range(M):
                        pm[m] = (1.0 - gamma_model) * pm[m] + gamma_model / M
                    mk = _sample(pm, np.random.random())
                    chosen_m[k] = mk
                    score[k] = F[mk, k]
                else:
                    # DisCo: Hedge-weighted committee mean + beta * (unweighted) disagreement
                    mu = 0.0
                    mean_u = 0.0
                    for m in range(M):
                        mu += pm[m] * F[m, k]
                        mean_u += F[m, k]
                    mean_u /= M
                    var = 0.0
                    for m in range(M):
                        dlt = F[m, k] - mean_u
                        var += dlt * dlt
                    var /= M
                    score[k] = mu + beta * math.sqrt(var)
                    if count_c > 0.0:
                        # staleness bonus (discounted-UCB count term): grows while an
                        # action is not played, so agreed-upon actions are re-checked
                        tau = 0.0
                        for k2 in range(K):
                            tau += ncount[k2]
                        if tau < math.e:
                            tau = math.e
                        nk = ncount[k]
                        if nk < 1e-3:
                            nk = 1e-3
                        score[k] += count_c * math.sqrt(math.log(tau) / nk)
            best = 0
            bv = -1e18
            for k in range(K):
                if score[k] > bv:
                    bv = score[k]
                    best = k
            for k in range(K):
                P[k] = gamma / n_active if active_from[k] <= t else 0.0
            P[best] += 1.0 - gamma
            _softmax_logw(logw[best], pm)
            topw[t] = pm.max()

        a = _sample(P, np.random.random())
        y = float(R[s, r, a])
        if count_c > 0.0:
            for k in range(K):
                ncount[k] *= count_discount
            ncount[a] += 1.0
        rewards[t] = y
        actions[t] = a

        mean_a = 0.0
        for m in range(M):
            mean_a += F[m, a]
        mean_a /= M
        v = 0.0
        for m in range(M):
            v += (F[m, a] - mean_a) ** 2
        disagree[t] = math.sqrt(v / M)

        # ---- update the networks of the played action, for every member, eq. (1)
        for m in range(M):
            w = 1.0
            if ips == 2:
                # literal reading of Eq. (1): indicator 1[k_hat = k], i.e. a network is
                # only updated when the played action is the greedy one, weight 1/P(k_hat)
                if select == SELECT_GLOBAL_EXP3:
                    g = 0
                    gv = -1e9
                    for k in range(K):
                        if active_from[k] <= t and F[m, k] > gv:
                            gv = F[m, k]
                            g = k
                    if a != g:
                        continue
                    w = 1.0 / Pm[m, a]
                else:
                    if P[a] < 0.5:  # a is not the greedy action of the shared policy
                        continue
                    w = 1.0 / P[a]
            if ips == 1:
                # NB2 / NB1: each member's own propensity; NB3 / DisCo: the shared P_t
                prop = Pm[m, a] if select == SELECT_GLOBAL_EXP3 else P[a]
                w = 1.0 / prop
                if ips_clip > 0.0 and w > ips_clip:
                    w = ips_clip
            if bootstrap == 1:
                w *= np.random.poisson(1.0)
                if w == 0.0:
                    continue
            _backward(W1, W2, m, a, Cs[m], idx_row, val_row, H[m, a], F[m, a], y, lrs[m] * w)

        # ---- update the model-selection weights
        if weights == WEIGHTS_EXP3:
            if select == SELECT_GLOBAL_EXP3:
                logw[0, m_used] += gamma_model * y / (pm[m_used] * M)  # eq. (3)
            else:
                # NB3: the EXP3 of the played action rewards the model that scored it
                _softmax_logw(logw[a], pm)
                mk = chosen_m[a]
                pmk = (1.0 - gamma_model) * pm[mk] + gamma_model / M
                logw[a, mk] += gamma_model * y / (pmk * M)
        else:
            # DisCo: all members predicted arm a and y is observed -> full-info Hedge,
            # with discounting so the weights can move again after a drift
            for m in range(M):
                loss = (F[m, a] - y) ** 2
                logw[a, m] = discount * logw[a, m] - eta * loss
    return rewards, actions, disagree, topw


@njit(cache=True)
def run_neuralucb(idx, val, R, rows, seg, active_from, W1, W2, C, lr, nu, lam, seed):
    """NeuralUCB (Zhou, Li & Gu, ICML 2020) on NeuralBandit's own network.

    One sigmoid network per action (W1 (1,K,D,C), W2 (1,K,C), the same architecture and
    SGD update as NB1). Exploration uses the gradient of the network's output with
    respect to its parameters, g = d f_k(x) / d theta_k, and the diagonal approximation
    of Z_k = lam I + sum_t g g^T used in the NeuralUCB experiments:
        score_k = f_k(x) + nu * sqrt( sum_j g_j^2 / Z_k[j] ).
    After playing a_t, Z_{a_t} += g^2 and one SGD step is taken on (f - r)^2 (online
    training instead of periodic full retraining).
    """
    np.random.seed(seed)
    T = rows.shape[0]
    K = W1.shape[1]
    D = W1.shape[2]
    nnz = idx.shape[1]
    Z1 = np.full((K, D, C), lam)
    Z2 = np.full((K, C), lam)
    H = np.zeros((K, C))
    F = np.zeros(K)
    rewards = np.zeros(T, dtype=np.float32)
    actions = np.zeros(T, dtype=np.int16)
    bonus = np.zeros(T, dtype=np.float32)
    for t in range(T):
        r = rows[t]
        s = seg[t]
        idx_row = idx[r]
        val_row = val[r]
        best = -1
        bv = -1e18
        bb = 0.0
        for k in range(K):
            if active_from[k] > t:
                continue
            out = _forward(W1, W2, 0, k, C, idx_row, val_row, H[k])
            F[k] = out
            dout = out * (1.0 - out)
            q = 0.0
            for c in range(C):
                hc = H[k, c]
                g2 = dout * hc
                q += g2 * g2 / Z2[k, c]
                gh = dout * W2[0, k, c] * hc * (1.0 - hc)
                for j in range(nnz):
                    g1 = gh * val_row[j]
                    q += g1 * g1 / Z1[k, idx_row[j], c]
            b = nu * math.sqrt(q)
            if out + b > bv:
                bv = out + b
                best = k
                bb = b
        a = best
        y = float(R[s, r, a])
        rewards[t] = y
        actions[t] = a
        bonus[t] = bb
        # update the confidence statistics of the played action, then one SGD step
        out = F[a]
        dout = out * (1.0 - out)
        for c in range(C):
            hc = H[a, c]
            g2 = dout * hc
            Z2[a, c] += g2 * g2
            gh = dout * W2[0, a, c] * hc * (1.0 - hc)
            for j in range(nnz):
                g1 = gh * val_row[j]
                Z1[a, idx_row[j], c] += g1 * g1
        _backward(W1, W2, 0, a, C, idx_row, val_row, H[a], out, y, lr)
    return rewards, actions, bonus


@njit(cache=True)
def optimistic_pretrain(W1, W2, Cs, idx, val, n_steps, target, lr, seed):
    """Optimistic initialisation: before the stream starts, take `n_steps` SGD steps per
    (member, action) network towards reward `target` on randomly drawn contexts, so an
    action that is never played keeps a high prediction instead of ~0.5 (its value at
    random initialisation). No real rewards are used."""
    np.random.seed(seed)
    M = W1.shape[0]
    K = W1.shape[1]
    Cmax = W1.shape[3]
    n = idx.shape[0]
    h = np.zeros(Cmax)
    for m in range(M):
        for k in range(K):
            for _ in range(n_steps):
                r = np.random.randint(n)
                out = _forward(W1, W2, m, k, Cs[m], idx[r], val[r], h)
                _backward(W1, W2, m, k, Cs[m], idx[r], val[r], h, out, target, lr)


def init_committee(M, K, D, Cs, seed, scale=0.5):
    """Uniform(-0.5, 0.5) initialisation, as in Algorithm 1; padding units stay 0."""
    rng = np.random.default_rng(seed)
    Cmax = int(max(Cs))
    W1 = np.zeros((M, K, D, Cmax))
    W2 = np.zeros((M, K, Cmax))
    for m in range(M):
        c = int(Cs[m])
        W1[m, :, :, :c] = rng.uniform(-scale, scale, size=(K, D, c))
        W2[m, :, :c] = rng.uniform(-scale, scale, size=(K, c))
    return W1, W2


PAPER_HIDDEN = (1, 5, 25, 50, 100)
PAPER_LR = (0.01, 0.1, 1.0)


def paper_grid():
    """The 15 models of the paper: hidden size x learning rate."""
    Cs = []
    lrs = []
    for c in PAPER_HIDDEN:
        for lr in PAPER_LR:
            Cs.append(c)
            lrs.append(lr)
    return np.array(Cs, dtype=np.int64), np.array(lrs, dtype=np.float64)
