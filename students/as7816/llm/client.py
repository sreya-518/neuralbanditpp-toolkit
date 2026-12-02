"""One cached, structured LLM call for the 6d controller (plan phase-6d §2, §4; D11, D25-D27).

Every answer is appended to a committed JSONL file under results/llm_cache/ and found again by its key = sha256(model, effort,
prompt hash, input JSON), searching every cache file, so replays need no API key and a shifted run replays its calm twin's
answers before the first shift. Live calls stop once the logged spend over all cache files reaches CAP. Refusals and answers that
fail the schema come back as None (= no change). Temperature cannot be set on these models, so the cache is what makes reruns
exact.
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "results/llm_cache"
PROMPTS = Path(__file__).resolve().parent / "prompts"
# $ per 1M input / output tokens; Anthropic price list via the claude-api skill (cached 2026-11-03); Haiku: prompts <= 100K tokens
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}
CAP = 15.0  # project-wide spending stop in dollars, all remaining phases (plan D27)
MENU = {"forget_over_10k_steps": (1 / 10_000, 10_000), "forget_over_20k_steps": (1 / 20_000, 20_000),
        "forget_over_50k_steps": (1 / 50_000, 50_000)}  # action -> (fade rate, steps): one memory length each (plan D6, D17)
RECHECK = "recheck_in_3k_steps"
CHECK = "check_other_arms_in_3k_steps"  # 6g: a recheck with gamma raised during its wait (plan phase-6g-category-check.md G1)
EXPLORE = {"explore_more_for_10k_steps": 10_000, "explore_more_for_20k_steps": 20_000,
           "explore_more_for_50k_steps": 50_000}  # 6e "exploration only, no forgetting": action -> steps at raised gamma
LABELS = ["lasting", "short_lived", "unsure"]
_BASE = ["no_change", *MENU, RECHECK]
MENUS = {"base": _BASE,  # 6d full model
         "explore": _BASE,  # 6e full model + exploration: the same actions + explore_more (true / false)
         "noforget": ["no_change", *EXPLORE, RECHECK],  # 6e exploration only, no forgetting
         "wait": _BASE,  # 6g LLM looks later: 6d's actions (own name: own schema in the cache key)
         "check": [*_BASE, CHECK]}  # 6g LLM with category check


def schema(menu="base"):
    """The JSON schema the API must answer in, for one menu (plan phase-6e R8)."""
    props = {"label": {"type": "string", "enum": LABELS}, "action": {"type": "string", "enum": MENUS[menu]},
             "reason": {"type": "string"}, **({"explore_more": {"type": "boolean"}} if menu == "explore" else {})}
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


def valid(ans, menu="base"):
    """True if ans has exactly the menu's fields, each of the right kind."""
    props = schema(menu)["properties"]
    if not isinstance(ans, dict) or set(ans) != set(props):
        return False
    types_ok = all(isinstance(ans[k], bool if p["type"] == "boolean" else str) for k, p in props.items())
    return types_ok and all(ans[k] in p["enum"] for k, p in props.items() if "enum" in p)


class SpendCap(RuntimeError):
    pass


_memo, _api = None, None


def entries(root=None):
    """Every logged call under results/llm_cache/ (or under root)."""
    for f in sorted((root or CACHE).rglob("*.jsonl")):
        for line in f.read_text().splitlines():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:  # another job's line, read mid-append: skip it this time
                pass


def cached():
    global _memo
    if _memo is None:
        _memo = {}
        for e in entries():
            if not e.get("repeat"):
                _memo.setdefault(e["key"], e)
    return _memo


def spent():
    """Re-read on every live call on purpose: parallel jobs then see each other's spend (overshoot <= one call per job)."""
    return sum(e.get("cost", 0.0) for e in entries())


def client():
    global _api
    if _api is None:
        import anthropic
        env = ROOT / ".env"
        if "ANTHROPIC_API_KEY" not in os.environ and env.exists():  # gitignored .env (CLAUDE.md)
            for line in env.read_text().splitlines():
                k, _, v = line.partition("=")
                if k.strip() == "ANTHROPIC_API_KEY":
                    os.environ[k.strip()] = v.strip().strip("'\"")
        _api = anthropic.Anthropic()
    return _api


def ask(cfg, payload, out, use_cache=True):
    """cfg = {model, effort, prompt, menu (default "base")}; payload = the input dict; out = this run's cache file. Returns the answer dict or None.
    use_cache=False (repeat / agreement checks) always calls the API and logs the entry with "repeat": true, never replayed."""
    system = (PROMPTS / f"{cfg['prompt']}.txt").read_text()
    if re.search(r"\[[A-Z]\]", system):  # [N] (6d), [K]/[A]/[W]/[C] (6g)
        raise ValueError(f"prompt {cfg['prompt']} still has a placeholder")
    user = json.dumps(payload, sort_keys=True)
    menu = cfg.get("menu", "base")
    parts = [cfg["model"], cfg["effort"], hashlib.sha256(system.encode()).hexdigest(), user]
    parts += [] if menu == "base" else [json.dumps(schema(menu), sort_keys=True)]  # 6d (base) keys stay exactly as they were
    key = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
    if use_cache and key in cached():
        return dict(cached()[key]["answer"] or {}) or None  # a copy: callers add fields
    if spent() >= CAP:
        raise SpendCap(f"logged LLM spend has reached the ${CAP} stop (plan D27)")
    t0 = time.perf_counter()
    r = client().messages.create(model=cfg["model"], max_tokens=16_000, system=system,
                                 output_config={"effort": cfg["effort"],
                                                "format": {"type": "json_schema", "schema": schema(menu)}},
                                 messages=[{"role": "user", "content": user}])
    try:  # refusal, max_tokens or a schema miss -> None (= no change); usage is logged either way
        ans = json.loads(next(b.text for b in r.content if b.type == "text"))
        ans = ans if r.stop_reason == "end_turn" and valid(ans, menu) else None
    except (StopIteration, json.JSONDecodeError):
        ans = None
    p_in, p_out = PRICE[cfg["model"]]
    u = r.usage
    e = {"key": key, "answer": ans, "model": r.model, "effort": cfg["effort"], "prompt": cfg["prompt"],
         "stop_reason": r.stop_reason, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
         "cost": (u.input_tokens * p_in + u.output_tokens * p_out) / 1e6, "seconds": time.perf_counter() - t0, "input": payload,
         **({} if use_cache else {"repeat": True})}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(e) + "\n")
    if use_cache:
        cached().setdefault(key, e)
    return dict(ans) if ans else None
