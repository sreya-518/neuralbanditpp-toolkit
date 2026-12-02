"""Track 8 with a REAL LLM tool (Claude Haiku 5.5 answers cached in results/llm_results*.csv).

usage: python experiments/run_llm_agent.py CONFIG SEED SCENARIO RAG COST REPLAY
  SCENARIO: change (the RAG tool switches to its renamed v2 prompt at step 25,000) | nochange
  RAG: rag (v1 retrieval, 80.8%) | rag2 (better retrieval, 86.8%)
  COST: price of one RAG call (zero-shot costs COST/2.5, kNN 0.01); REPLAY: replays per step of cached answers
Stream: 50,000 fresh plots (the first 50k stream rows of the tool experiments), each seen once.
"""
import sys, itertools
import numpy as np
from common import ROOT, save_run, downsample_cumsum, Timer
from neuralbandit_pp.data import load_stream
from neuralbandit_pp.llm.tools import load_llm_answers
from neuralbandit_pp.llm.tool_agent import run_tool_agent

N, CHANGE_AT = 50_000, 25_000
#        name:              (tool set, map_mode, ucb, reprobe)
CONFIGS = {"own_only":          ("own", 0, 0.0, 0),
           "llm_only_naive":    ("llm", 0, 0.0, 0),
           "llm_only_FINALmaps": ("llm", 3, 0.1, 1),
           "router_no_map":     ("all", 0, 0.0, 0),
           "router_shared_thompson": ("all", 1, 0.0, 0),
           "router_FINAL":      ("all", 3, 0.1, 1)}
PERM = np.array(list(itertools.permutations(range(7))), np.int64)


def main(config, seed, scen, rag, cost, replay):
    idx, y, D, _ = load_stream("paper")
    bank = np.load(ROOT / "results" / "tool_bank.npz")
    rows = bank["pool"][:N]
    f1, f2 = ROOT / "results" / "llm_results.csv", ROOT / "results" / "llm_results2.csv"
    path = f2 if rag == "rag2" else f1
    ans = load_llm_answers(path, rag, N)
    if scen == "change":
        ans[CHANGE_AT:] = load_llm_answers(path, rag + "_v2", N)[CHANGE_AT:]      # real renamed LLM tool
    zs = load_llm_answers(f1, "zs", N)
    tset, mm, ucb, reprobe = CONFIGS[config]
    if tset == "own":
        tools, costs, has_own = np.zeros((N, 0), np.int64), np.array([0.0]), True
    elif tset == "llm":
        tools, costs, has_own = ans[:, None], np.array([cost]), False
    else:
        tools = np.stack([ans, zs, bank["knn5"][:N].astype(np.int64)], 1)
        costs, has_own = np.array([0.0, cost, cost / 2.5, 0.01]), True
    prior = 5.0 if config == "router_shared_thompson" else 0.0
    with Timer() as tm:
        net, used, cor, ntrig = run_tool_agent(idx[rows], y[rows], D, tools, costs, N, 0, has_own, 400, 0.04, 2e-6,
                                               seed, 0.02, 0.005, mm, 0.999, prior, ucb, reprobe, replay,
                                               10**9, 0, 0, 0, PERM, 150, 0.01, 256)
    rag_i = 1 if has_own else 0
    out = dict(config=config, seed=seed, scenario=scen, rag=rag, cost=cost, replay=replay, cum_net=float(net.sum()),
               first_5k=float(net[:5000].sum()), first_half=float(net[:CHANGE_AT].sum()),
               second_half=float(net[CHANGE_AT:].sum()), acc_last_10k=float(cor[-10000:].mean()),
               llm_use_first_half=float(np.mean(used[:CHANGE_AT] == rag_i)) if tset != "own" else 0.0,
               llm_use_after_change=float(np.mean(used[CHANGE_AT + 2000:] == rag_i)) if tset != "own" else 0.0,
               triggers=int(ntrig), seconds=tm.seconds)
    save_run("llm", f"{config}__{seed}__{scen}__{rag}__c{cost}__r{replay}", out, downsample_cumsum(net, 250))
    print(out, flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], int(a[2]), a[3], a[4], float(a[5]), int(a[6]))
