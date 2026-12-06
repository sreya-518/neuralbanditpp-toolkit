"""Build any agent in the paper from its name.

Result files are named <name>_seed<k>.npy, so the names below are also the file
names in results/. Hyperparameters are the paper's (Sections 3.2, 4.1 and 4.2).

Reproduction (Section 3)
  random, banditron, linucb, cts         baselines (gamma 0.01, alpha 0.5, v 0.1)
  nb2, nb3                               15 NB1 models (hidden {1,5,25,50,100} x lr {0.01,0.1,1}),
                                         gamma 0.005, gamma_model 0.1, rule A
  nb1_h<C>_lr<lr>                        single NB1, gamma 0.005, rule A
  banditron_g<g>, linucb_a<a>, cts_v<v>  baseline tuning grid (seed 0)

Update rules (Section 3.6)
  nb2_rule<R>, nb3_rule<R>               R in {B, C}
  nb1_rule<R>_h<C>_lr<lr>                single NB1 under rule R

NeuralBandit++ and extension baselines (Sections 4-5)
  ensce_g<g>_lr<lr>                      NeuralBandit++ (Ens-CE): 10 x (100 hidden), averaging,
                                         cross-entropy, rule C, gamma g. Main: ensce_g0.005_lr1
  boot_avg_p1                            Ens-SE: same ensemble, squared error, gamma 0
  boot_avg_p1_g<g>                       Ens-SE plus gamma random exploration
  boot_avg                               Ens-SE, bootstrapped (each member trains w.p. 0.8)
  nb1g0_h<C>_lr<lr>                      single NB1, gamma 0 (rule A = rule B when gamma = 0)
  nb1ce_g<g>_lr<lr>                      single NB1 (100 hidden) with cross-entropy
  nucb_nu<nu>_lam<lam>, nts_nu<nu>_lam<lam>   Neural UCB / Neural TS (diagonal Z)
  ensp1_b<beta>                          Ens-SE plus UCB bonus beta x spread (tuning grid)

Ablations (Section 6)
  boot_avg_m5, boot_avg_m5_p1            5-member ensembles (bootstrapped / not)
  nb1s_h<C>_lr<lr>                       single NB1 with fan-in scaled initial weights
  boot_ts                                bootstrapped ensemble Thompson sampling
  boot_ucb_b<beta>                       bootstrapped ensemble with UCB bonus
  comm_<ts|ucb>_<A|E>[_b<beta>]          NB2's heterogeneous committee used as an ensemble,
                                         rule A or E (= Rule C, weight 1)

In EnsembleBandit, rule 'E' is Rule C (train on every play, step lr).
"""
from .bandit import (RandomAgent, BanditronAgent, LinUCBAgent, CTSAgent,
                     NeuralBandit1, NeuralBandit2, NeuralBandit3)
from .ensemble import EnsembleBandit, make_bootstrap, make_committee
from .scaled_init import NeuralBandit1Scaled
from .neural_ucb import NeuralUCB
from .ce_loss import NeuralBandit1CE
from .update_rules import RULES

N_ACTIONS = 7
N_FEATURES = 94
SIZES, LRS = [1, 5, 25, 50, 100], [0.01, 0.1, 1]
GAMMA, GAMMA_MODEL = 0.005, 0.1


def _h_lr(part_h, part_lr):
    return int(part_h[1:]), float(part_lr[2:])


def make_agent(name, seed, n_actions=N_ACTIONS, n_features=N_FEATURES):
    K, D = n_actions, n_features

    # ---- update-rule variants: 'nb2_ruleB', 'nb3_ruleC', 'nb1_ruleC_h100_lr1'
    if '_rule' in name:
        parts = name.split('_')
        base, rule = parts[0], parts[1][len('rule'):]
        cls = RULES[(base, rule)]
        if base == 'nb1':
            h, lr = _h_lr(parts[2], parts[3])
            return cls(K, D, n_hidden=h, lr=lr, gamma=GAMMA, seed=seed)
        return cls(K, D, SIZES, LRS, gamma=GAMMA, gamma_model=GAMMA_MODEL, seed=seed)

    # ---- reproduction
    if name == 'random':    return RandomAgent(K, seed=seed)
    if name == 'banditron': return BanditronAgent(K, D, gamma=0.01, seed=seed)
    if name == 'linucb':    return LinUCBAgent(K, D, alpha=0.5)
    if name == 'cts':       return CTSAgent(K, D, v=0.1, seed=seed)
    if name == 'nb2':       return NeuralBandit2(K, D, SIZES, LRS, gamma=GAMMA, gamma_model=GAMMA_MODEL, seed=seed)
    if name == 'nb3':       return NeuralBandit3(K, D, SIZES, LRS, gamma=GAMMA, gamma_model=GAMMA_MODEL, seed=seed)
    # baseline tuning grid, e.g. 'banditron_g0.05', 'linucb_a0.1', 'cts_v0.5'
    if name.startswith('banditron_g'): return BanditronAgent(K, D, gamma=float(name[len('banditron_g'):]), seed=seed)
    if name.startswith('linucb_a'):    return LinUCBAgent(K, D, alpha=float(name[len('linucb_a'):]))
    if name.startswith('cts_v'):       return CTSAgent(K, D, v=float(name[len('cts_v'):]), seed=seed)

    # ---- Neural UCB / Neural TS, e.g. 'nucb_nu0.01_lam1.0', 'nts_nu0.01_lam0.1'
    if name.startswith(('nucb_', 'nts_')):
        kind, nu, lam = name.split('_')
        return NeuralUCB(K, D, 100, 1.0, nu=float(nu[2:]), lam=float(lam[3:]),
                         mode='ucb' if kind == 'nucb' else 'ts', seed=seed)

    # ---- single networks
    if name.startswith('nb1g0_'):                    # gamma 0, e.g. 'nb1g0_h100_lr1'
        _, h, lr = name.split('_')
        h, lr = _h_lr(h, lr)
        return NeuralBandit1(K, D, n_hidden=h, lr=lr, gamma=0.0, seed=seed)
    if name.startswith('nb1s_'):                     # fan-in scaled init, e.g. 'nb1s_h1000_lr0.1'
        _, h, lr = name.split('_')
        h, lr = _h_lr(h, lr)
        return NeuralBandit1Scaled(K, D, n_hidden=h, lr=lr, gamma=GAMMA, seed=seed)
    if name.startswith('nb1ce_'):                    # cross-entropy, 100 hidden, e.g. 'nb1ce_g0_lr0.1'
        _, g, lr = name.split('_')
        return NeuralBandit1CE(K, D, n_hidden=100, lr=float(lr[2:]), gamma=float(g[1:]), seed=seed)
    if name.startswith('nb1_'):                      # gamma 0.005, e.g. 'nb1_h100_lr1'
        _, h, lr = name.split('_')
        h, lr = _h_lr(h, lr)
        return NeuralBandit1(K, D, n_hidden=h, lr=lr, gamma=GAMMA, seed=seed)

    # ---- ensembles of 10 x (100 hidden, lr 1), averaging (ucb with beta 0), rule E (= Rule C)
    if name.startswith('ensce_'):                    # NeuralBandit++, e.g. 'ensce_g0.005_lr1'
        _, g, lr = name.split('_')
        return EnsembleBandit(make_bootstrap(seed, lr=float(lr[2:]), n_features=D), mode='ucb', beta=0.0,
                              rule='E', boot_p=1.0, gamma=float(g[1:]), loss='ce', seed=seed)
    if name.startswith('ensp1_b'):                   # UCB bonus grid, e.g. 'ensp1_b0.1'
        return EnsembleBandit(make_bootstrap(seed, n_features=D), mode='ucb', beta=float(name[len('ensp1_b'):]),
                              rule='E', boot_p=1.0, seed=seed)
    if name.startswith('boot_avg_p1_g'):             # e.g. 'boot_avg_p1_g0.005'
        return EnsembleBandit(make_bootstrap(seed, n_features=D), mode='ucb', beta=0.0, rule='E', boot_p=1.0,
                              gamma=float(name[len('boot_avg_p1_g'):]), seed=seed)
    if name == 'boot_avg_p1':
        return EnsembleBandit(make_bootstrap(seed, n_features=D), mode='ucb', beta=0.0, rule='E', boot_p=1.0, seed=seed)
    if name == 'boot_avg':
        return EnsembleBandit(make_bootstrap(seed, n_features=D), mode='ucb', beta=0.0, rule='E', boot_p=0.8, seed=seed)
    if name == 'boot_avg_m5':
        return EnsembleBandit(make_bootstrap(seed, n_members=5, n_features=D), mode='ucb', beta=0.0,
                              rule='E', boot_p=0.8, seed=seed)
    if name == 'boot_avg_m5_p1':
        return EnsembleBandit(make_bootstrap(seed, n_members=5, n_features=D), mode='ucb', beta=0.0,
                              rule='E', boot_p=1.0, seed=seed)
    if name == 'boot_ts':
        return EnsembleBandit(make_bootstrap(seed, n_features=D), mode='ts', rule='E', boot_p=0.8, seed=seed)
    if name.startswith('boot_ucb_b'):                # e.g. 'boot_ucb_b0.1'
        return EnsembleBandit(make_bootstrap(seed, n_features=D), mode='ucb', beta=float(name[len('boot_ucb_b'):]),
                              rule='E', boot_p=0.8, seed=seed)

    # ---- NB2's committee as an ensemble, e.g. 'comm_ts_A', 'comm_ucb_E_b0.0'
    if name.startswith('comm_'):
        parts = name.split('_')
        mode, rule = parts[1], parts[2]
        beta = float(parts[3][1:]) if len(parts) > 3 else 1.0
        return EnsembleBandit(make_committee(seed, n_features=D), mode=mode, beta=beta, rule=rule, seed=seed)

    raise ValueError(f'unknown agent name: {name}')
