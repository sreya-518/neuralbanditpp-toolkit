"""NeuralBandit1/2/3 (Allesiardo et al., 2014) as numba kernels.

All committee members ("models") are stored in shared flat arrays so that one forward pass computes every
model's prediction for every action:

    W1 : (K, D, H)  input->hidden weights, H = total number of hidden units over all M models
    B1 : (K, H)     hidden biases (only used if bias=True; the paper's networks have no biases)
    W2 : (K, H)     hidden->output weights
    B2 : (K, M)     output biases (only used if bias=True)
    h_start : (M+1,) model m owns hidden units h_start[m] : h_start[m+1]
    lr : (M,)       learning rate (lambda) of each model

Network = one hidden sigmoid layer, sigmoid output, quadratic loss, online SGD (paper, Section 3).
Contexts are binary with exactly `nnz` active features, so the forward/backward passes only touch the
weights of active inputs (x_j = 1).

Update rule: only the networks of the played action k~ are updated (in every committee member), with a plain
SGD step. DEVIATION FROM THE PAPER: Eq. 1 additionally divides the step by P_t(k~). With the paper's
gamma = 0.005 this multiplies explored-arm steps by ~1400, saturates the sigmoid units and collapses the policy
(measured: NB2 ~64% / NB3 ~32% vs ~81% / ~73% without it), so we omit the 1/P factor. Rationale and evidence:
docs/baselines.md section 4. NB1 is NB2 with M = 1.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

# selector codes
SEL_SINGLE = 0  # NB1 / NB2: one EXP3 over models (M = 1 -> NB1)
SEL_PER_ACTION = 1  # NB3: one EXP3 per action

# NB3 EXP3 update modes
EXP3_PLAYED = 0  # only the EXP3 of the played action receives the reward
EXP3_ALL = 1  # every action's EXP3 credits its drawn model with the observed reward

PAPER_HIDDEN = (1, 5, 25, 50, 100)
PAPER_LRS = (0.01, 0.1, 1.0)


@njit(cache=True, inline="always")
def _sigmoid(z):
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


@njit(cache=True, inline="always")
def _sample(p):
    u = np.random.random()
    c = 0.0
    for i in range(p.shape[0]):
        c += p[i]
        if u < c:
            return i
    return p.shape[0] - 1


@njit(cache=True)
def _exp3_probs(logw, g, out):
    M = logw.shape[0]
    mx = logw.max()
    s = 0.0
    for i in range(M):
        out[i] = math.exp(logw[i] - mx)
        s += out[i]
    for i in range(M):
        out[i] = (1.0 - g) * out[i] / s + g / M


@njit(cache=True)
def _exp3_update(logw, probs, m, reward, g):
    # paper Eq. 3 (in log space): w_m <- w_m * exp(g * y / (P(m) * M))
    M = logw.shape[0]
    logw[m] += g * reward / (probs[m] * M)
    mx = logw.max()  # renormalize to avoid overflow; probabilities are unchanged
    for i in range(M):
        logw[i] -= mx


@njit(cache=True)
def _forward(W1, B1, W2, B2, h_start, act, use_bias, A, out):
    """A[k, h] = hidden activations, out[m, k] = predicted reward of action k by model m."""
    K, _, H = W1.shape
    M = out.shape[0]
    for k in range(K):
        for h in range(H):
            A[k, h] = B1[k, h] if use_bias else 0.0
        for jj in range(act.shape[0]):
            j = act[jj]
            for h in range(H):
                A[k, h] += W1[k, j, h]
        for h in range(H):
            A[k, h] = _sigmoid(A[k, h])
        for m in range(M):
            s = B2[k, m] if use_bias else 0.0
            for h in range(h_start[m], h_start[m + 1]):
                s += W2[k, h] * A[k, h]
            out[m, k] = _sigmoid(s)


@njit(cache=True)
def _backward(W1, B1, W2, B2, h_start, lr, lr_out, act, use_bias, A, out, k, y):
    """One SGD step on 0.5*(o - y)^2 for action k's network of every model.

    lr: learning rate of the hidden layer (W1, B1); lr_out: learning rate of the output layer (W2, B2).
    """
    M = out.shape[0]
    for m in range(M):
        o = out[m, k]
        d_o = (o - y) * o * (1.0 - o)
        step = lr[m]
        step_o = lr_out[m]
        for h in range(h_start[m], h_start[m + 1]):
            a = A[k, h]
            d_h = d_o * W2[k, h] * a * (1.0 - a)  # uses W2 before its update
            W2[k, h] -= step_o * d_o * a
            for jj in range(act.shape[0]):
                W1[k, act[jj], h] -= step * d_h
            if use_bias:
                B1[k, h] -= step * d_h
        if use_bias:
            B2[k, m] -= step_o * d_o


# re-initialization modes for the re-learning mode
REINIT_NONE = 0
REINIT_OUTPUT = 1  # hidden->output weights only
REINIT_ALL = 2  # all weights (equivalent to restarting the networks)


@njit(cache=True)
def run_committee(
    active, rows, labels,  # data: (N, nnz) active features, (T,) row index, (T,) rewarded action
    W1, B1, W2, B2, h_start, lr,  # networks (modified in place)
    gamma, gamma_model, selector, exp3_mode, use_bias,
    seed, log_every,
    # re-learning mode (all inactive by default -> identical to the original algorithms)
    triggers,  # sorted int64 array of steps at which re-learning mode starts (oracle or detector)
    relearn_len,  # number of steps the mode stays active
    gamma_boost,  # exploration rate while active (< 0: unchanged)
    lr_mult,  # learning-rate multiplier while active
    reset_exp3,  # reset EXP3 weights to uniform when the mode starts
    reinit_mode,  # REINIT_NONE / REINIT_OUTPUT / REINIT_ALL when the mode starts
    init_scale,
    reinit_shrink,  # soft reset: w <- shrink * w + (1 - shrink) * fresh_init; 0 = hard re-initialization
    # Page-Hinkley drift detector on the prediction residual e_t = predicted reward - observed reward
    use_detector,
    ph_delta,  # tolerated increase of the residual mean
    ph_lambda,  # alarm threshold
    det_warmup,  # no alarms before this step
    det_cooldown,  # no alarms for this many steps after an alarm (detector restarts after it)
    log_residual,  # also return the per-step residual e_t (for offline detector tuning)
    out_lr_mult,  # warm restart: output-layer learning rate starts at out_lr_mult x and decays (cosine) to 1x
    replay_k,  # experience replay: extra SGD updates per step on samples drawn from the post-trigger buffer
    replay_size,  # capacity of the replay buffer (filled only with data observed after the latest trigger)
    ph_delta_s,  # second, slow Page-Hinkley test for gradual drift (more sensitive delta, larger lambda);
    ph_lambda_s,  # it shares the residual mean and cooldown with the fast test. ph_lambda_s <= 0 disables it
):
    np.random.seed(seed)
    K, D, H = W1.shape
    M = lr.shape[0]
    T = rows.shape[0]

    A = np.zeros((K, H))
    out = np.zeros((M, K))
    p_act = np.zeros(K)
    greedy = np.zeros(M, dtype=np.int64)
    lr_boost = lr * lr_mult
    lr_t = lr.copy()
    lr_out_t = lr.copy()
    relearn_start = 0
    buf_row = np.zeros(max(replay_size, 1), dtype=np.int64)
    buf_act = np.zeros(max(replay_size, 1), dtype=np.int64)
    buf_y = np.zeros(max(replay_size, 1))
    buf_n = 0
    buf_pos = 0

    n_exp3 = 1 if selector == SEL_SINGLE else K
    logw = np.zeros((n_exp3, M))
    pm = np.zeros((n_exp3, M))
    drawn = np.zeros(K, dtype=np.int64)

    rewards = np.zeros(T, dtype=np.int8)
    greedy_ok = np.zeros(T, dtype=np.int8)  # was the exploitation choice correct?
    n_log = (T + log_every - 1) // log_every
    prob_log = np.zeros((n_log, n_exp3, M), dtype=np.float32)
    model_acc_log = np.zeros((n_log, M), dtype=np.float32)  # per-model greedy accuracy within each window
    sat_log = np.zeros((n_log, M), dtype=np.float32)  # share of saturated hidden units, a(1-a) < 0.01
    w1_log = np.zeros((n_log, M), dtype=np.float32)  # mean |W1| per model
    w2_log = np.zeros((n_log, M), dtype=np.float32)  # mean |W2| per model

    n_trig = triggers.shape[0]
    next_trig = 0
    relearn_until = -1

    # Page-Hinkley state (statistics restart after each alarm)
    ph_n = 0
    ph_mean = 0.0
    ph_m = 0.0
    ph_min = 0.0
    ph_ms = 0.0
    ph_ms_min = 0.0
    use_slow = ph_lambda_s > 0.0
    det_ready = det_warmup
    fire_now = False
    alarms = np.full(T // max(det_cooldown, 1) + 2, -1, dtype=np.int64)
    alarm_src = np.full(alarms.shape[0], -1, dtype=np.int64)  # 0 = fast test fired, 1 = slow test
    n_alarms = 0
    residual = np.zeros(T if log_residual else 1, dtype=np.float64)

    m_t = 0
    for t in range(T):
        # ---- re-learning mode: starts at oracle trigger steps or one step after a detector alarm
        start = fire_now
        fire_now = False
        while next_trig < n_trig and triggers[next_trig] <= t:
            next_trig += 1
            start = True
        if start:
            relearn_until = t + relearn_len
            relearn_start = t
            buf_n = 0
            buf_pos = 0
            if reset_exp3:
                for e in range(n_exp3):
                    for m in range(M):
                        logw[e, m] = 0.0
            if reinit_mode != REINIT_NONE:
                for k in range(K):
                    for h in range(H):
                        W2[k, h] = reinit_shrink * W2[k, h] + (1.0 - reinit_shrink) * np.random.uniform(
                            -init_scale, init_scale)
                        if reinit_mode == REINIT_ALL:
                            for j in range(D):
                                W1[k, j, h] = reinit_shrink * W1[k, j, h] + (1.0 - reinit_shrink) * \
                                    np.random.uniform(-init_scale, init_scale)
        active_mode = t < relearn_until
        g_t = gamma_boost if (active_mode and gamma_boost >= 0.0) else gamma
        if active_mode:
            # cosine decay of the output-layer multiplier from out_lr_mult (at the trigger) to 1 (end of window)
            frac = (t - relearn_start) / max(relearn_len, 1)
            omult = 1.0 + (out_lr_mult - 1.0) * 0.5 * (1.0 + math.cos(math.pi * frac))
            for m in range(M):
                lr_t[m] = lr_boost[m]
                lr_out_t[m] = lr_boost[m] * omult
        else:
            for m in range(M):
                lr_t[m] = lr[m]
                lr_out_t[m] = lr[m]

        act = active[rows[t]]
        label = labels[t]
        _forward(W1, B1, W2, B2, h_start, act, use_bias, A, out)

        for e in range(n_exp3):
            _exp3_probs(logw[e], gamma_model, pm[e])
        li = t // log_every
        if t % log_every == 0:
            prob_log[li] = pm
            for m in range(M):
                n_sat = 0
                s1 = 0.0
                s2 = 0.0
                for k in range(K):
                    for h in range(h_start[m], h_start[m + 1]):
                        a = A[k, h]
                        if a * (1.0 - a) < 0.01:
                            n_sat += 1
                        s2 += abs(W2[k, h])
                        for j in range(D):
                            s1 += abs(W1[k, j, h])
                nh = K * (h_start[m + 1] - h_start[m])
                sat_log[li, m] = n_sat / nh
                w2_log[li, m] = s2 / nh
                w1_log[li, m] = s1 / (nh * D)

        for m in range(M):
            greedy[m] = np.argmax(out[m])
            if greedy[m] == label:
                model_acc_log[li, m] += 1.0

        if selector == SEL_SINGLE:
            m_t = _sample(pm[0]) if M > 1 else 0
            k_hat = greedy[m_t]
        else:  # NB3
            for k in range(K):
                drawn[k] = _sample(pm[k])
            best = -1.0
            k_hat = 0
            for k in range(K):
                s = out[drawn[k], k]
                if s > best:
                    best = s
                    k_hat = k

        for k in range(K):
            p_act[k] = g_t / K
        p_act[k_hat] += 1.0 - g_t
        k_play = _sample(p_act)
        y = 1.0 if k_play == label else 0.0
        rewards[t] = 1 if k_play == label else 0
        greedy_ok[t] = 1 if k_hat == label else 0

        # ---- drift detector: Page-Hinkley test for an increase in the mean prediction residual.
        # The residual compares the reward the acting model predicted for the played action with the reward
        # actually received ("rewards stray from expected performance"). It only observes: no RNG use.
        if use_detector:
            pred = out[m_t, k_play] if selector == SEL_SINGLE else out[drawn[k_play], k_play]
            e_t = pred - y
            if log_residual:
                residual[t] = e_t
            ph_n += 1
            ph_mean += (e_t - ph_mean) / ph_n
            ph_m += e_t - ph_mean - ph_delta
            if ph_m < ph_min:
                ph_min = ph_m
            if use_slow:
                ph_ms += e_t - ph_mean - ph_delta_s
                if ph_ms < ph_ms_min:
                    ph_ms_min = ph_ms
            src = -1
            if t >= det_ready:
                if ph_m - ph_min > ph_lambda:
                    src = 0
                elif use_slow and ph_ms - ph_ms_min > ph_lambda_s:
                    src = 1
            if src >= 0:
                alarms[n_alarms] = t
                alarm_src[n_alarms] = src
                n_alarms += 1
                fire_now = True
                det_ready = t + det_cooldown
                ph_n = 0
                ph_mean = 0.0
                ph_m = 0.0
                ph_min = 0.0
                ph_ms = 0.0
                ph_ms_min = 0.0

        _backward(W1, B1, W2, B2, h_start, lr_t, lr_out_t, act, use_bias, A, out, k_play, y)

        if selector == SEL_SINGLE:
            if M > 1:
                _exp3_update(logw[0], pm[0], m_t, y, gamma_model)
        elif exp3_mode == EXP3_PLAYED:
            _exp3_update(logw[k_play], pm[k_play], drawn[k_play], y, gamma_model)
        else:
            for k in range(K):
                _exp3_update(logw[k], pm[k], drawn[k], y, gamma_model)

        # ---- experience replay (re-learning mode only): store the new observation, then re-train on
        # random past observations from after the trigger (pre-trigger data reflects the old reward rules)
        if active_mode and replay_k > 0:
            buf_row[buf_pos] = rows[t]
            buf_act[buf_pos] = k_play
            buf_y[buf_pos] = y
            buf_pos = (buf_pos + 1) % replay_size
            if buf_n < replay_size:
                buf_n += 1
            for _ in range(replay_k):
                i = np.random.randint(buf_n)
                act_r = active[buf_row[i]]
                _forward(W1, B1, W2, B2, h_start, act_r, use_bias, A, out)
                _backward(W1, B1, W2, B2, h_start, lr_t, lr_out_t, act_r, use_bias, A, out, buf_act[i], buf_y[i])

    for li in range(n_log):  # counts -> fractions
        n_in = min(log_every, T - li * log_every)
        for m in range(M):
            model_acc_log[li, m] /= n_in
    return rewards, greedy_ok, prob_log, model_acc_log, sat_log, w1_log, w2_log, alarms[:n_alarms], residual, alarm_src[:n_alarms]


def init_networks(K, D, hidden_sizes, rng, use_bias=False, init_scale=0.5):
    """Uniform(-0.5, 0.5) init (paper, Algorithm 1) for every model and action."""
    hidden_sizes = np.asarray(hidden_sizes, dtype=np.int64)
    h_start = np.concatenate([[0], np.cumsum(hidden_sizes)]).astype(np.int64)
    H, M = int(h_start[-1]), len(hidden_sizes)
    W1 = rng.uniform(-init_scale, init_scale, size=(K, D, H))
    W2 = rng.uniform(-init_scale, init_scale, size=(K, H))
    if use_bias:
        B1 = rng.uniform(-init_scale, init_scale, size=(K, H))
        B2 = rng.uniform(-init_scale, init_scale, size=(K, M))
    else:
        B1, B2 = np.zeros((K, H)), np.zeros((K, M))
    return W1, B1, W2, B2, h_start


def paper_grid():
    """The 15 models of the paper: hidden sizes {1,5,25,50,100} x learning rates {0.01,0.1,1}."""
    return [(c, lr) for c in PAPER_HIDDEN for lr in PAPER_LRS]


def run_neural_bandit(
    data, stream, *, variant="nb2", models=None, hidden=None, lr=None,
    gamma=0.005, gamma_model=0.1, exp3_mode="played",
    bias=False, seed=0, log_every=5000,
    relearn_at="none", relearn_len=50_000, gamma_boost=-1.0, lr_mult=1.0, reset_exp3=False, reinit="none",
    reinit_shrink=0.0, ph_delta=0.05, ph_lambda=50.0, det_warmup=50_000, det_cooldown=50_000,
    log_residual=False, out_lr_mult=1.0, replay_k=0, replay_size=20_000, ph_delta_s=0.01, ph_lambda_s=0.0,
):
    """Run NB1 / NB2 / NB3 on a stream. Returns a dict of per-step logs.

    NB1: pass `hidden` and `lr` (single model). NB2/NB3: `models` = list of (hidden, lr); default = paper grid.

    Re-learning mode (off by default, so the defaults give the original algorithms):
      relearn_at   "none" | "oracle" (trigger exactly at the stream's true drift points; diagnostic upper bound)
                   | "detector" (Page-Hinkley drift detector on the prediction residual; the proposed method)
      relearn_len  steps the mode stays active after a trigger
      gamma_boost  exploration rate while active (< 0 keeps gamma)
      lr_mult      learning-rate multiplier while active
      reset_exp3   reset the committee's EXP3 weights to uniform at the trigger
      reinit       "none" | "output" | "all": re-initialize network weights at the trigger
      reinit_shrink  soft reset: w <- shrink*w + (1-shrink)*fresh init (0 = hard reset)
      ph_delta, ph_lambda, det_warmup, det_cooldown   Page-Hinkley detector settings (relearn_at="detector")
      out_lr_mult  warm restart: output-layer learning rate x out_lr_mult at the trigger, cosine decay to 1x
                   over relearn_len steps
      ph_delta_s, ph_lambda_s  optional second, slow Page-Hinkley test for gradual drift (ph_lambda_s > 0 turns it
                   on); an alarm from either test restarts both and starts the shared cooldown
      replay_k, replay_size  experience replay during the re-learning window: replay_k extra SGD updates per
                   step on random samples from a buffer of the last replay_size post-trigger observations
    With relearn_at="detector" and no action enabled, the detector only observes (rewards are unchanged).
    """
    variant = variant.lower()
    if variant == "nb1":
        if hidden is None or lr is None:
            raise ValueError("NB1 needs `hidden` and `lr`")
        models = [(int(hidden), float(lr))]
        selector = SEL_SINGLE
    elif variant in ("nb2", "nb3"):
        models = paper_grid() if models is None else [(int(c), float(l)) for c, l in models]
        selector = SEL_SINGLE if variant == "nb2" else SEL_PER_ACTION
    else:
        raise ValueError(f"unknown variant {variant}")

    if relearn_at == "none":
        triggers = np.zeros(0, dtype=np.int64)
    elif relearn_at == "oracle":
        triggers = np.asarray(stream.drift_points, dtype=np.int64)
    elif relearn_at == "detector":
        triggers = np.zeros(0, dtype=np.int64)
    else:
        raise ValueError(f"unknown relearn_at {relearn_at!r}")
    reinit_mode = {"none": REINIT_NONE, "output": REINIT_OUTPUT, "all": REINIT_ALL}[reinit]

    K, D = data.k, data.d
    init_scale = 0.5
    rng = np.random.default_rng(seed)
    W1, B1, W2, B2, h_start = init_networks(K, D, [c for c, _ in models], rng, use_bias=bias,
                                            init_scale=init_scale)
    lrs = np.array([l for _, l in models], dtype=np.float64)

    rewards, greedy_ok, prob_log, model_acc, sat, w1, w2, alarms, residual, alarm_src = run_committee(
        data.active, stream.rows, stream.labels,
        W1, B1, W2, B2, h_start, lrs,
        float(gamma), float(gamma_model), selector,
        {"played": EXP3_PLAYED, "all": EXP3_ALL}[exp3_mode],
        bool(bias), int(rng.integers(2**31 - 1)), int(log_every),
        triggers, int(relearn_len), float(gamma_boost), float(lr_mult), bool(reset_exp3), reinit_mode,
        float(init_scale), float(reinit_shrink),
        relearn_at == "detector", float(ph_delta), float(ph_lambda), int(det_warmup), int(det_cooldown),
        bool(log_residual), float(out_lr_mult), int(replay_k), int(replay_size),
        float(ph_delta_s), float(ph_lambda_s),
    )
    return {
        "rewards": rewards,
        "greedy_ok": greedy_ok,
        "exp3_probs": prob_log,
        "model_acc": model_acc,
        "saturation": sat,
        "w1_mean_abs": w1,
        "w2_mean_abs": w2,
        "relearn_triggers": triggers if relearn_at != "detector" else alarms + 1,
        "alarms": alarms,
        "alarm_source": alarm_src,
        **({"residual": residual} if log_residual else {}),
        "models": np.array(models, dtype=np.float64),
        "weights_finite": bool(np.isfinite(W1).all() and np.isfinite(W2).all()),
    }
