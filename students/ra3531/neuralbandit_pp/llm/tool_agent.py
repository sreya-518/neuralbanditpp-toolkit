"""Tool-using bandit agent (Track 8, llm/).

Each round the agent can answer with its own NeuralBandit++ network for free or pay to call a tool: an LLM (zero-shot or retrieval-augmented prompt), or a classical model.
A cost-aware router (llm/router.py) chooses, the chosen helper's answer goes through a label map, the reward is right/wrong minus the call cost.

Problem that was addressed is tool interface drift: a tool can change what its outputs mean (an API renames its categories, a prompt update renumbers the classes).
The tool is still good, but a naive agent sees it suddenly "fail", stops calling it, and never finds out it could still use it.

This method (Final configuration: map_mode=3, ucb=0.1, reprobe=1):
1. Label maps (nonstationary/latent_map.py) for every helper: a shared map (environment relabelling, learned from all helpers) and a PER-TOOL map (one tool renamed its outputs).
For each helper the agent uses whichever map has the better counterfactual score: when a success reveals the true label, both maps can be checked ("would you have been right?")
without extra calls.
2. UCB map selection instead of Thompson sampling: optimistic only where the evidence is weak, so it costs nothing when nothing drifts.
3. Abandonment-aware re-probing: if a tool's success rate collapses while the agent's own network is still fine, the problem is that tool, its per-tool map is reset
and it is called for a short burst (prob. 0.3 per round, at most 3000 times) so the map can relearn its new labels.

Options kept for the comparisons in the paper: map_mode 0 (no map)/1 (shared only, the earlier method when ucb=0)/2 (per-tool only)/3 (hybrid),
n_replay (cache paid answers and replay them to the own network), agree (realign a tool by agreement with the own network - a negative result)."""

import numpy as np
from numba import njit
from ..data import K, true_label
from ..models.shared_trunk import init_params, forward, update
from ..nonstationary.latent_map import (map_init, map_choose_thompson, map_choose_ucb, map_update, map_latent_label, map_best)
from .router import router_init, router_forward, router_update

@njit(cache=True)
def choose_with_map(S, F, g, ucb):
    return map_choose_ucb(S, F, g, ucb) if ucb > 0.0 else map_choose_thompson(S, F, g)

"""idx/labels: the stream; tool_out[i, f] = answer of frozen tool f on row i (0..6).
Helpers: 0 = own network (if has_own), then the tools. costs[helper] = price of a call.
rename_at/rename_tool/rename_shift: simulated interface drift (tool's answers shifted by rename_shift from
step rename_at on), use rename_at > T when tool_out already contains a real renamed tool (LLM experiment).
Returns (net reward per step, helper used per step, correct per step, number of re-probing triggers)."""
@njit(cache=True)
def run_tool_agent(idx, labels, n_features, tool_out, costs, T, drift_every, has_own, H, lr0, decay, seed,
                   eps_tool, eps_label, map_mode, disc, off_prior, ucb, reprobe, n_replay,
                   rename_at, rename_tool, rename_shift, agree, PERM, n_collect, router_lr, HR):
    np.random.seed(seed)
    A = 1 if has_own else 0
    n_tools = tool_out.shape[1]
    nH = A + n_tools                                         # number of helpers
    W1, b1, W3, b3 = init_params(n_features, H)              # own network
    h = np.empty(H); p = np.empty(K); dh = np.empty(H)       # router: inputs = context features + the own network's answer (one-hot)
    n_in = n_features + K
    R1, rb1, Rc, R2, rb2 = router_init(n_in, nH, HR)
    hz = np.zeros(HR); dz = np.zeros(HR); success = np.zeros(nH)
    active = np.zeros(idx.shape[1] + 1, np.int64)
    S, F = map_init(off_prior)                              # label maps: shared (S, F) and one per helper (S2[m], F2[m])
    S2 = np.zeros((nH, K, K)); F2 = np.zeros((nH, K, K))
    for m in range(nH):
        Sm, Fm = map_init(off_prior)
        S2[m] = Sm; F2[m] = Fm
    score_shared = np.full(nH, 0.5); score_own = np.full(nH, 0.5); use_own_map = np.zeros(nH, np.int64)     # re-probing state
    ema = np.full(nH, 0.5); best_ema = np.zeros(nH); probe_left = np.zeros(nH, np.int64); n_trig = 0        # agreement realignment state (negative result, kept for reproducibility)
    realign = np.zeros((nH, K), np.int64)
    for m in range(nH):
        for k in range(K):
            realign[m, k] = k
    co = np.zeros((nH, K, K)); agr = np.full(nH, 0.5); best_agr = np.zeros(nH)
    collecting = np.zeros(nH, np.int64); n_coll = np.zeros(nH, np.int64)                                    # replay cache for the own network
    BUF = 50000
    bi = np.zeros(BUF, np.int64); bl = np.zeros(BUF, np.int64); bk = np.zeros(BUF); nbuf = 0
    answer = np.zeros(nH, np.int64); raw = np.zeros(nH, np.int64)
    net = np.zeros(T, np.float32); used = np.zeros(T, np.int8); correct = np.zeros(T, np.uint8)
    conf = 0.0
    for t in range(T):
        lr = lr0 / (1.0 + decay * t)
        i = t % len(idx)
        x = idx[i].astype(np.int64)
        y = true_label(labels[i], t, drift_every)               # every helper's answer (tools' answers are only used if the tool is called and paid for)
        if A == 1:
            forward(x, W1, b1, W3, b3, h, p)
            answer[0] = np.argmax(p); conf = p[answer[0]]
        for f in range(n_tools):
            rv = tool_out[i, f]
            if f == rename_tool and t >= rename_at:
                rv = (rv + rename_shift) % K
            raw[A + f] = rv
            answer[A + f] = realign[A + f, rv] if agree == 1 else rv    # router: which helper? (inputs: context + own answer)
        n_act = len(x)
        for q in range(n_act):
            active[q] = x[q]
        if A == 1:
            active[n_act] = n_features + answer[0]; n_act += 1
        router_forward(active, n_act, conf, R1, rb1, Rc, R2, rb2, hz, success)
        best_v = -1e9; m_used = 0
        for m in range(nH):
            v = success[m] - costs[m]
            if v > best_v:
                best_v = v; m_used = m
        if np.random.random() < eps_tool:
            m_used = np.random.randint(nH)
        for q in range(A, nH):                               # forced re-probing burst
            if probe_left[q] > 0 and np.random.random() < 0.3:
                m_used = q; probe_left[q] -= 1
                break                                       # translate the helper's answer through its label map, explore, observe reward
        if map_mode == 2:
            for m in range(nH): use_own_map[m] = 1
        elif map_mode == 3:
            for m in range(nH): use_own_map[m] = 1 if score_own[m] > score_shared[m] else 0
        else:
            for m in range(nH): use_own_map[m] = 0
        gl = answer[m_used]; a_play = gl
        if map_mode >= 1:
            if use_own_map[m_used] == 1:
                a_play = choose_with_map(S2[m_used], F2[m_used], gl, ucb)
            else:
                a_play = choose_with_map(S, F, gl, ucb)
        explored = False
        if np.random.random() < eps_label:
            a_play = np.random.randint(K); explored = True
        r = 1.0 if a_play == y else 0.0
        net[t] = r - (0.0 if explored else costs[m_used]); used[t] = m_used; correct[t] = 1 if r == 1.0 else 0  # abandonment-aware re-probing
        if reprobe == 1 and not explored:
            ema[m_used] += 0.01 * (r - ema[m_used])
            if t > 20000 and ema[m_used] > best_ema[m_used]:
                best_ema[m_used] = ema[m_used]
            if (m_used >= A and probe_left[m_used] == 0 and best_ema[m_used] > 0.5
                    and ema[m_used] < 0.5 * best_ema[m_used] and (A == 0 or ema[0] > 0.8 * best_ema[0])):
                n_trig += 1; probe_left[m_used] = 3000; best_ema[m_used] = 0.0; ema[m_used] = 0.5
                S2[m_used] = 0.0; F2[m_used] = 0.0                      # forget this tool's old map
                score_own[m_used] = 1.0; score_shared[m_used] = 0.0     # agreement realignment (option)
        if agree == 1 and m_used >= A and A == 1:
            own = answer[0]; rv = raw[m_used]
            co[m_used, own, rv] += 1.0
            hit = 1.0 if realign[m_used, rv] == own else 0.0
            agr[m_used] += 0.01 * (hit - agr[m_used])
            if t > 20000 and collecting[m_used] == 0 and agr[m_used] > best_agr[m_used]:
                best_agr[m_used] = agr[m_used]
            if collecting[m_used] == 1:
                n_coll[m_used] += 1
                if n_coll[m_used] >= n_collect:                     # best label matching = max total co-occurrence
                    bs = -1.0; bp = 0
                    for pi in range(PERM.shape[0]):
                        sc = 0.0
                        for b in range(K):
                            sc += co[m_used, PERM[pi, b], b]
                        if sc > bs:
                            bs = sc; bp = pi
                    for b in range(K):
                        realign[m_used, b] = PERM[bp, b]
                    collecting[m_used] = 0; probe_left[m_used] = 0; agr[m_used] = best_agr[m_used]
            elif probe_left[m_used] == 0 and best_agr[m_used] > 0.5 and agr[m_used] < 0.6 * best_agr[m_used]:
                n_trig += 1; collecting[m_used] = 1; n_coll[m_used] = 0; probe_left[m_used] = 100000
                co[m_used] = 0.0                            # update the maps (hybrid: score both on this round, counterfactually)
        if map_mode == 3 and not explored:
            a_sh = map_best(S, F, gl); a_ow = map_best(S2[m_used], F2[m_used], gl)
            if a_sh == a_play: score_shared[m_used] += 0.01 * (r - score_shared[m_used])
            elif r == 1.0: score_shared[m_used] += 0.01 * (0.0 - score_shared[m_used])
            if a_ow == a_play: score_own[m_used] += 0.01 * (r - score_own[m_used])
            elif r == 1.0: score_own[m_used] += 0.01 * (0.0 - score_own[m_used])
        if map_mode >= 1 and not explored:
            if map_mode != 2 and (agree == 0 or m_used < A):
                map_update(S, F, gl, a_play, r, disc)
            if map_mode >= 2:
                map_update(S2[m_used], F2[m_used], gl, a_play, r, disc)     # train the own network (on every round: it learns from the tools' revealed labels too)
        if A == 1:
            ell = a_play
            if map_mode >= 1:
                ell = map_latent_label(S2[0], F2[0], a_play) if use_own_map[0] == 1 else map_latent_label(S, F, a_play)
            P = 1.0 if not explored else eps_label / K
            update(x, ell, r, P, lr, 3.0, 0.0, 1, W1, b1, W3, b3, h, p, dh)
            if n_replay > 0 and not explored:
                j = t % BUF; bi[j] = i; bl[j] = ell; bk[j] = r
                if nbuf < BUF: nbuf += 1
                for _ in range(n_replay):
                    q = np.random.randint(nbuf)
                    update(idx[bi[q]].astype(np.int64), bl[q], bk[q], 1.0, lr, 3.0, 0.0, 1, W1, b1, W3, b3, h, p, dh)   # train the router on the chosen helper only
        if not explored:
            router_update(active, n_act, conf, m_used, r, router_lr, R1, rb1, Rc, R2, rb2, hz, success, dz)
    return net, used, correct, n_trig
