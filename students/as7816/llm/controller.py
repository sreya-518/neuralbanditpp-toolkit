"""LLM controller (plan phase-6d §2; phase-6e §2): one structured call per look, two roles in one answer (drift monitor: label;
memory manager: action) plus a one-sentence reason. Forget actions map to (fade rate, steps) through llm.client.MENU; in 6e,
`explore_more` (menu "explore") and the explore actions (menu "noforget") raise NB1's exploration rate for a period; in 6g
(menu "check") `check_other_arms_in_3k_steps` is a recheck with exploration raised during its wait."""

from llm.client import CACHE, CHECK, EXPLORE, MENU, RECHECK, ask


def llm_controller(policy):
    """policy.llm = {model, effort, prompt, cache, menu}; answers go to results/llm_cache/<cache>/seed<s>.jsonl."""
    a = ask(policy.llm, policy.summary(), CACHE / policy.llm["cache"] / f"seed{policy.seed}.jsonl")
    if a is None:  # refusal or invalid answer = no change (logged in the cache file)
        return None
    if a["action"] in MENU:
        a["rho"], a["length"] = MENU[a["action"]]
    elif a["action"] in (RECHECK, CHECK):
        a["recheck"] = policy.RECHECK_AFTER  # NeuralBandit1Ctrl allows it on look 1 only (look 2: no change)
    # 6e: raised exploration for an explore action's steps, or (explore_more) for as long as the chosen action lasts;
    # 6g: the check = raised exploration during the recheck wait (ignored on look 2, where a check is invalid = no change)
    steps = EXPLORE.get(a["action"]) or (a["action"] == CHECK or a.get("explore_more")) and a.get("length", policy.RECHECK_AFTER)
    if steps:
        a["gamma"], a["gamma_length"] = policy.explore_gamma, steps
    return a
