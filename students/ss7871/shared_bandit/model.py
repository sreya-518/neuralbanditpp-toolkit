"""Shared-trunk contextual bandits using the reproduction's training rules."""
import numpy as np
from numba import njit


@njit(cache=True)
def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-max(-700.0, min(700.0, v))))


@njit(cache=True)
def probabilities(logw, gamma):
    w = np.exp(logw - np.max(logw))
    return (1.0-gamma)*w/np.sum(w) + gamma/len(w)


@njit(cache=True)
def draw(p):
    u = np.random.random()
    acc = 0.0
    for i in range(len(p)):
        acc += p[i]
        if u < acc:
            return i
    return len(p)-1


@njit(cache=True)
def predict(row, trunk, heads, width):
    # Encode the context once, then predict a reward for every action.
    hidden = np.zeros(trunk.shape[0])
    scores = np.empty(heads.shape[0])
    active = np.flatnonzero(row)
    for h in range(width):
        v = 0.0
        for f in active:
            v += trunk[h,f]*row[f]
        hidden[h] = sigmoid(v)
    for a in range(len(scores)):
        v = 0.0
        for h in range(width):
            v += heads[a,h]*hidden[h]
        scores[a] = sigmoid(v)
    return hidden, scores


@njit(cache=True)
def selected_prediction(row, trunk, heads, width, action):
    """Compute the shared features and only the selected head for an update."""
    hidden = np.zeros(trunk.shape[0])
    active = np.flatnonzero(row)
    output = 0.0
    for h in range(width):
        v = 0.0
        for f in active:
            v += trunk[h,f]*row[f]
        hidden[h] = sigmoid(v)
        output += heads[action,h]*hidden[h]
    return hidden, sigmoid(output)


@njit(cache=True)
def update(row, action, reward, propensity, trunk, heads, width, rate, weight_cap=0.0):
    hidden, q = selected_prediction(row, trunk, heads, width, action)
    delta = (reward-q)*q*(1-q)
    # Limit the inverse-probability multiplier when the capped variant is used.
    weight = 1.0/propensity
    if weight_cap > 0.0:
        weight = min(weight, weight_cap)
    step = rate*weight
    active = np.flatnonzero(row)
    # Update the shared encoder and selected action head; other heads stay fixed.
    for h in range(width):
        old_head = heads[action,h]
        hidden_delta = delta*old_head*hidden[h]*(1-hidden[h])
        for f in active:
            trunk[h,f] += step*hidden_delta*row[f]
        heads[action,h] += step*delta*hidden[h]


@njit(cache=True)
def shared_train(x, y, order, start, rounds, sizes, rates, variant, seed,
               gamma=.005, model_gamma=.1, drift_every=0, weight_cap=0.0):
    np.random.seed(seed)
    k = 7
    m = len(sizes)
    maximum = np.max(sizes)
    trunks = np.random.uniform(-.5,.5,(m,maximum,x.shape[1]))
    heads = np.random.uniform(-.5,.5,(m,k,maximum))
    logw = np.zeros(m)
    selections = np.zeros(m,dtype=np.int64)
    rewards = np.zeros(rounds,dtype=np.uint8)
    for t in range(rounds):
        idx = order[(start+t)%len(order)]
        row = x[idx]
        # EXP3 chooses a configuration; epsilon-greedy chooses an action.
        pmodel = probabilities(logw,model_gamma)
        chosen = draw(pmodel) if variant == 2 else 0
        selections[chosen] += 1
        _, scores = predict(row,trunks[chosen],heads[chosen],sizes[chosen])
        p = np.full(k,gamma/k)
        p[np.argmax(scores)] += 1.0-gamma
        action = draw(p)
        label = (int(y[idx])+(t//drift_every if drift_every else 0))%k
        reward = 1.0 if action == label else 0.0
        rewards[t] = int(reward)
        # Every configuration learns from the reward for the selected action.
        for j in range(m):
            update(row,action,reward,p[action],trunks[j],heads[j],sizes[j],rates[j],weight_cap)
        # Update the preference for the configuration that made the decision.
        if variant == 2:
            logw[chosen] += model_gamma*reward/(m*pmodel[chosen])
            logw -= np.max(logw)
    return rewards,logw,selections,trunks,heads


@njit(cache=True)
def shared_run(x, y, order, start, rounds, sizes, rates, variant, seed,
               gamma=.005, model_gamma=.1, drift_every=0, weight_cap=0.0):
    rewards,logw,selections,_,_=shared_train(x,y,order,start,rounds,sizes,rates,
        variant,seed,gamma,model_gamma,drift_every,weight_cap)
    return rewards,logw,selections


def parameter_count(sizes, dimension, actions=7):
    """Count active trainable weights, excluding unused padded storage."""
    return int(sum(int(width)*(dimension+actions) for width in sizes))
