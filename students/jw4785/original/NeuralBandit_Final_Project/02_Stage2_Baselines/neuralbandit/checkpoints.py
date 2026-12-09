"""Load our numeric-only NPZ checkpoints, with pickle disabled."""
import json
import numpy as np
from .agents import NeuralBandit1,LinUCB


def load_checkpoint(path):
    with np.load(path,allow_pickle=False) as s:
        kind=str(s['class'])
        if kind=='NeuralBandit1':
            agent=NeuralBandit1(int(s['n_features']),int(s['n_actions']),hidden_size=int(s['hidden_size']),
                               learning_rate=float(s['learning_rate']),epsilon=float(s['epsilon']),seed=0)
            agent.W1=s['W1'].copy();agent.W2=s['W2'].copy()
        elif kind=='LinUCB':
            agent=LinUCB(int(s['n_features']),int(s['n_actions']),alpha=float(s['alpha']),seed=0)
            agent.A_inv=s['A_inv'].copy();agent.b=s['b'].copy()
        else:raise ValueError('unsupported checkpoint class')
        agent.n_updates=int(s['n_updates'])
        agent.rng.bit_generator.state=json.loads(str(s['rng_state_json']))
    return agent
