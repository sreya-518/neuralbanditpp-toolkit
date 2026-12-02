"""Controllers for NeuralBandit1Ctrl's alarm hook (plan phase-6c §2; phase-6d §2): controller(policy) -> decision dict or None.

Named in CONTROLLERS so configs pick one by name (and the name is part of the saved-run key).
"""

import json

from llm.controller import llm_controller
from nonstationary.drift import worse_by_2se


def rule_controller(policy):
    """A/B (6c Q5/R1): every alarm -> the policy's fixed boost (configs: 1/20k for 20k steps, one memory length)."""
    return {"rho": policy.boost_rho, "length": policy.boost_length}


def recheck_rule(policy):
    """Rule + recheck (6d D22), no LLM: look 1 -> look again after 3k steps; look 2 -> the fixed boost only if NB1's mean surprise
    over the last 3k steps is still below the 20k steps before them by more than 2 SE of the difference; else no change."""
    if policy.look == 1:
        return {"recheck": policy.RECHECK_AFTER}
    rec, bef = policy.windows()
    s = policy.surprises(bef.start)  # the last before + recent steps only
    return rule_controller(policy) if worse_by_2se(s[rec.start - bef.start:], s[:bef.stop - bef.start]) else None


def probe(policy):
    """6d spike check: never boosts; logs the LLM's would-be input at every alarm (diagnostics: alarm_summary)."""
    return {"summary": json.dumps(policy.summary(), sort_keys=True)}


def check_probe(policy):
    """6g burst check (plan phase-6g-category-check.md step 2, G10): never boosts; look 1 logs the input and always checks (recheck
    with gamma = policy.explore_gamma for the wait; the calm twin sets explore_gamma to the base gamma); look 2 logs the input."""
    s = {"summary": json.dumps(policy.summary(), sort_keys=True)}
    return {**s, "recheck": policy.RECHECK_AFTER, "gamma": policy.explore_gamma, "gamma_length": policy.RECHECK_AFTER} \
        if policy.look == 1 else s


CONTROLLERS = {"rule": rule_controller, "recheck_rule": recheck_rule, "probe": probe, "check_probe": check_probe, "llm": llm_controller}
