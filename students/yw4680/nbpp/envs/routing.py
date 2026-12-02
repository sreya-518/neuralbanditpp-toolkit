"""Cost-aware LLM routing on RouterBench as a contextual bandit.

A prompt arrives (context = its sentence embedding), the router calls one of
the LLMs (arm) and observes only that call's quality q in [0, 1] and cost c.
The utility is u = q - lam * min(c / c_ref, c_max), with c_ref the mean
GPT-4 cost per query, so lam is the quality a router is willing to give up
to save one average GPT-4 call.  Learners receive u rescaled to [0, 1].

Scenarios (all on the online split, never on the offline split that trains
the supervised router and the PCA projection):
* stationary  - random order, all models available;
* new_model   - one model is missing and joins after a third of the stream;
* price_cut   - one model's price is multiplied by ``factor`` half-way;
* task_shift  - knowledge/commonsense multiple-choice prompts first, then
  generation tasks (math, code, chat, summarisation, Chinese tasks).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from ..llm.embed import ContextProjector

SHORT = {
    "WizardLM/WizardLM-13B-V1.2": "WizardLM-13B",
    "claude-instant-v1": "Claude-Instant",
    "claude-v1": "Claude-1",
    "claude-v2": "Claude-2",
    "gpt-3.5-turbo-1106": "GPT-3.5",
    "gpt-4-1106-preview": "GPT-4",
    "meta/code-llama-instruct-34b-chat": "CodeLlama-34B",
    "meta/llama-2-70b-chat": "Llama-2-70B",
    "mistralai/mistral-7b-chat": "Mistral-7B",
    "mistralai/mixtral-8x7b-chat": "Mixtral-8x7B",
    "zero-one-ai/Yi-34B-Chat": "Yi-34B",
}
MULTIPLE_CHOICE = ("mmlu", "hellaswag", "arc-challenge", "winogrande")
C_MAX = 3.0


@dataclass
class RoutingData:
    X: np.ndarray            # (N, d) contexts
    Q: np.ndarray            # (N, K) quality
    Ct: np.ndarray           # (N, K) cost / c_ref
    cost_usd: np.ndarray     # (N, K) dollars per query
    family: np.ndarray       # (N,) task family
    models: list             # short model names
    offline: np.ndarray      # indices of the labelled offline split
    online: np.ndarray       # indices of the online stream
    c_ref: float

    def arm(self, name):
        return self.models.index(name)


def load_routing(data_dir="data", rep="emb", dim=64, offline_frac=0.2, split_seed=0):
    z = np.load(os.path.join(data_dir, "routerbench_processed.npz"), allow_pickle=True)
    Q, C = z["Q"].astype(np.float64), z["C"]
    models = [SHORT[m] for m in z["models"]]
    perm = np.random.default_rng(split_seed).permutation(len(Q))
    n_off = int(offline_frac * len(Q))
    offline, online = np.sort(perm[:n_off]), perm[n_off:]
    raw = z[rep].astype(np.float64)
    X = ContextProjector(dim).fit(raw[offline]).transform(raw)
    c_ref = C[offline, models.index("GPT-4")].mean()
    return RoutingData(X=X, Q=Q, Ct=C / c_ref, cost_usd=C, family=z["family"],
                       models=models, offline=offline, online=online, c_ref=c_ref)


@dataclass
class Scenario:
    name: str
    order: np.ndarray                  # prompt index of every round
    arm_perm: np.ndarray               # arm j is model arm_perm[j]
    n_init_arms: int
    arrival_t: int | None = None       # arm n_init_arms joins at this round
    price_t: int | None = None
    price_arm: int | None = None       # arm index (after arm_perm)
    price_factor: float = 1.0
    change_t: int | None = None        # round of the change, for plots
    meta: dict = field(default_factory=dict)


def _shuffled(idx, rng, passes=1):
    return np.concatenate([rng.permutation(idx) for _ in range(passes)])


def stationary(data, seed, passes=1):
    rng = np.random.default_rng(1000 + seed)
    K = len(data.models)
    return Scenario("stationary", _shuffled(data.online, rng, passes), np.arange(K), K)


def new_model(data, seed, model="GPT-4", frac=1 / 3):
    rng = np.random.default_rng(1000 + seed)
    K = len(data.models)
    j = data.arm(model)
    perm = np.array([i for i in range(K) if i != j] + [j])
    order = _shuffled(data.online, rng)
    t = int(frac * len(order))
    return Scenario("new_model", order, perm, K - 1, arrival_t=t, change_t=t,
                    meta={"model": model})


def price_cut(data, seed, model="GPT-4", factor=0.1, frac=0.5):
    rng = np.random.default_rng(1000 + seed)
    K = len(data.models)
    order = _shuffled(data.online, rng)
    t = int(frac * len(order))
    return Scenario("price_cut", order, np.arange(K), K, price_t=t,
                    price_arm=data.arm(model), price_factor=factor, change_t=t,
                    meta={"model": model, "factor": factor})


def task_shift(data, seed):
    rng = np.random.default_rng(1000 + seed)
    K = len(data.models)
    mc = np.isin(data.family[data.online], MULTIPLE_CHOICE)
    first, second = rng.permutation(data.online[mc]), rng.permutation(data.online[~mc])
    return Scenario("task_shift", np.concatenate([first, second]), np.arange(K), K,
                    change_t=len(first))


SCENARIOS = {"stationary": stationary, "new_model": new_model,
             "price_cut": price_cut, "task_shift": task_shift}


def utilities(data, sc, lam, c_max=C_MAX):
    """Per-round utility matrix (T, K) with the scenario's price changes and
    a mask of the arms available at each round."""
    T, K = len(sc.order), len(sc.arm_perm)
    Q = data.Q[sc.order][:, sc.arm_perm]
    Ct = data.Ct[sc.order][:, sc.arm_perm].copy()
    usd = data.cost_usd[sc.order][:, sc.arm_perm].copy()
    if sc.price_t is not None:
        Ct[sc.price_t:, sc.price_arm] *= sc.price_factor
        usd[sc.price_t:, sc.price_arm] *= sc.price_factor
    U = Q - lam * np.minimum(Ct, c_max)
    avail = np.ones((T, K), dtype=bool)
    if sc.arrival_t is not None:
        avail[:sc.arrival_t, sc.n_init_arms:] = False
    return U, Q, usd, avail
