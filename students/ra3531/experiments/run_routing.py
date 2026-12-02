"""Track 8 with real LLMs at scale: routing prompts among LLMs with saved answers (no API cost).

usage: python experiments/run_routing.py SOURCE SCENARIO CONFIG LAMBDA SEED
  SOURCE:   routerbench (11 LLMs, ~36k prompts; needs data/routerbench/routerbench_0shot.pkl) | routellm (GPT-4 vs Mixtral, MMLU)
  SCENARIO: stat | downgrade (from the middle of the stream the strongest model silently serves the weakest model's answers)
  CONFIG:   router (cost-aware router) | router_reprobe (+ abandonment-aware re-probing, the part of FINAL that applies)
            | baselines (every fixed model, random, oracle, and an offline router trained with full labels)
The router is the same code as in the Track 8 tool experiments (llm/tool_agent.py) with no own network: the
helpers are the LLMs. Each prompt is seen once; the first 10% of prompts are calibration only.
"""
import os, sys, itertools
os.environ["NBPP_N_ARMS"] = "2"                     # answer space {correct, wrong}: see tool_out below
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".numba_cache_2arms"))
import numpy as np
from common import save_run, downsample_cumsum, Timer
from neuralbandit_pp.routing import routing_stream

# The latent label map is OFF here: the outcome is only "correct / wrong", so there is no label space to remap
# (with the map on, it would learn to translate "wrong" into the right answer, i.e. read the reward - not allowed).
CONF = {"router": (0, 0.0, 0.0, 0), "router_reprobe": (0, 0.0, 0.0, 1)}


def apply_scenario(s, scen):
    C = s["correct"].copy()
    T = len(C); t0 = T // 2 if scen == "downgrade" else T
    acc = C[: T // 10].mean(0)                       # model strength from the start of the stream only
    strong, weak = int(acc.argmax()), int(acc.argmin())
    if scen == "downgrade":
        C[t0:, strong] = C[t0:, weak]
    return C, t0, strong


def main(source, scen, config, lam, seed):
    lam, seed = float(lam), int(seed)
    s = routing_stream(source, lam, seed=0)
    C, t0, strong = apply_scenario(s, scen)
    price, T = s["price"], len(C)
    out = dict(source=source, scenario=scen, config=config, lam=lam, seed=seed, models=s["models"],
               price=price.tolist(), n_stream=T, downgraded=s["models"][strong] if scen == "downgrade" else None)
    if config == "baselines":
        gain = C - price[None, :]
        out.update({f"fixed:{m}": float(gain[:, j].mean()) for j, m in enumerate(s["models"])})
        out["fixed_acc"] = C.mean(0).tolist()
        out["random"] = float(gain.mean())
        out["oracle"] = float(gain.max(1).mean())
        out["best_fixed_in_hindsight"] = float(gain.mean(0).max())
        # offline router trained with FULL outcomes of every model on the first 10% of the stream (then frozen)
        from sklearn.linear_model import LogisticRegression
        from scipy.sparse import csr_matrix
        n_cal = T // 10
        X = csr_matrix((np.ones(s["idx"].size), s["idx"].ravel(), np.arange(0, s["idx"].size + 1, s["idx"].shape[1])),
                       shape=(T, s["n_features"]))
        P = np.column_stack([LogisticRegression(max_iter=2000).fit(X[:n_cal], C[:n_cal, j]).predict_proba(X)[:, 1]
                             if 0 < C[:n_cal, j].mean() < 1 else np.full(T, C[:n_cal, j].mean())
                             for j in range(C.shape[1])])
        pick = np.argmax(P - price[None, :], 1)
        g = gain[np.arange(T), pick]
        out["offline_router_full_labels"] = float(g[n_cal:].mean())
        out["offline_router_after_t0"] = float(g[t0:].mean()) if t0 < T else None
        save_run("routing", f"{source}__{scen}__baselines__{lam}__{seed}", out)
        print(out, flush=True); return
    from neuralbandit_pp.llm.tool_agent import run_tool_agent
    from neuralbandit_pp.data import K
    tool_out = (1 - C).astype(np.int64)              # each LLM "answers" 0 (= the right answer) when it is correct
    y = np.zeros(T, np.int64)
    perm = np.array(list(itertools.permutations(range(K))), np.int64)
    costs = price.astype(np.float64)
    mm, prior, ucb, reprobe = CONF[config]
    with Timer() as tm:
        net, used, cor, ntrig = run_tool_agent(s["idx"], y, s["n_features"], tool_out, costs, T, 0, False, 400, 0.04,
                                               2e-6, seed, 0.02, 0.005, mm, 0.999, prior, ucb, reprobe, 0,
                                               T + 1, 0, 1, 0, perm, 150, 0.01, 256)
    n_cal = T // 10
    out.update(net_reward=float(net[n_cal:].mean()), accuracy=float(cor[n_cal:].mean()),
               mean_price=float(costs[used[n_cal:]].mean()),
               use=np.bincount(used, minlength=len(costs)).tolist(), triggers=int(ntrig), seconds=tm.seconds)
    if t0 < T:
        out.update(net_after_t0=float(net[t0:].mean()), net_0_2k=float(net[t0:t0 + 2000].mean()),
                   net_last_5k=float(net[-5000:].mean()),
                   use_strong_before=float(np.mean(used[t0 - 5000:t0] == strong)),
                   use_strong_0_2k=float(np.mean(used[t0:t0 + 2000] == strong)),
                   use_strong_last_5k=float(np.mean(used[-5000:] == strong)))
    save_run("routing", f"{source}__{scen}__{config}__{lam}__{seed}", out, downsample_cumsum(net, 100))
    print({k: v for k, v in out.items() if k not in ("models", "price")}, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:6])
