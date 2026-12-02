"""6d: summary(), recheck, schedule mode, rule + recheck, and the cached LLM call (plan phase-6d §7). No API calls: fake client."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import llm.client as client
from algorithms.neuralbandit import NeuralBandit1Ctrl
from nonstationary.controller import CONTROLLERS

from tests.toy import K, play, stream

KW = dict(rho=1e-3, d=6, hidden=3, lam=0.5, gamma=0.2, seed=1)
LLM = {"model": "claude-haiku-5-5", "effort": "high", "prompt": "test", "cache": "test"}
ALLOWED = {"look", "click_rate", "mean_surprise", "arms_played_enough", "arms_worse", "arms", "history"}


def ctrl(threshold=0.5, **kw):
    return NeuralBandit1Ctrl(K, threshold=threshold, **{**KW, **kw})


class FakeAPI:
    """Stands in for anthropic.Anthropic(): answers `action`, counts calls."""

    def __init__(self, action="no_change", stop="end_turn"):
        self.action, self.stop, self.calls, self.extra = action, stop, 0, {}
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        text = json.dumps({"label": "unsure", "action": self.action, "reason": "test", **self.extra})
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=self.stop, model=kw["model"],
                               usage=SimpleNamespace(input_tokens=1000, output_tokens=2000))


@pytest.fixture
def fake(tmp_path, monkeypatch):
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts/test.txt").write_text("test prompt")
    monkeypatch.setattr(client, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(client, "PROMPTS", tmp_path / "prompts")
    monkeypatch.setattr("llm.controller.CACHE", tmp_path / "cache")
    monkeypatch.setattr(client, "_memo", None)
    api = FakeAPI()
    monkeypatch.setattr(client, "_api", api)
    return api


def run_until_alarm(p, n=3000):
    for x, av, click in stream(n):
        a = p.select(x, avail=av)
        p.update(x, a, int(click[a]))
        if p.alarms:
            return


def test_summary_matches_hand_computation_and_only_whitelisted_keys():
    p = ctrl(1e9)
    acts, rew = play(p, 5000)
    s = p.summary()
    assert set(s) == ALLOWED and s["history"] is None and str(p.t) not in json.dumps(s)  # no step number
    acts, rew, est = np.array(acts), np.array(rew, float), np.frombuffer(p._est, np.float32).astype(float)
    assert s["click_rate"] == {"recent": round(rew[2000:].mean(), 3), "before": round(rew[:2000].mean(), 3)}
    assert s["mean_surprise"]["recent"] == round((rew - est)[2000:].mean(), 3)
    for row in s["arms"]:
        k = int(row["arm"].split("_")[1])
        on = acts[2000:] == k
        assert on.sum() >= 30
        assert row["click_rate"]["recent"] == round(rew[2000:][on].mean(), 3)
        assert row["estimate"]["recent"] == round(est[2000:][on].mean(), 3)
        assert row["play_share"]["recent"] == round(on.mean(), 3)
    assert s["arms_played_enough"] == len(s["arms"]) and 0 <= s["arms_worse"] <= len(s["arms"])


def test_recheck_pauses_ph_then_second_look_and_second_recheck_is_no_change(monkeypatch):
    monkeypatch.setitem(CONTROLLERS, "always_recheck", lambda p: {"recheck": 50, "action": "recheck_in_3k_steps"})
    p = ctrl(controller="always_recheck")
    run_until_alarm(p)
    t0, fed = p.alarms[0]["step"], []
    p.ph = SimpleNamespace(drift_detected=False, update=fed.append)
    for x, av, click in stream(60, seed=5):
        a = p.select(x, avail=av)
        p.update(x, a, int(click[a]))
    assert [a["look"] for a in p.alarms[:2]] == [1, 2] and p.alarms[1]["step"] == t0 + 50
    assert len(fed) == 0 and p.rho == p.base_rho and p.recheck_at == 0  # nothing fed while waiting; look 2 recheck = no change
    assert p.prev["action"] == "no_change"  # history reports what was applied, not the invalid answer
    assert p.ph is not None and not isinstance(p.ph, SimpleNamespace)  # PH restarted after the final no-change


def test_schedule_mode_looks_at_offset_plus_multiples_and_skips_during_boost(monkeypatch):
    monkeypatch.setitem(CONTROLLERS, "boost", lambda p: {"rho": 0.05, "length": 250})
    p = ctrl(schedule_every=100, controller="boost", recent=50)
    off = 50 + int(np.random.default_rng([KW["seed"], 6]).integers(100))  # first look in [recent, recent + every)
    play(p, 2000)
    steps = [a["step"] for a in p.alarms]
    assert steps[0] == off and all((s - off) % 100 == 0 for s in steps)
    assert np.diff(steps).min() >= 300 and p.skipped > 0  # looks inside a 250-step boost were skipped


def test_recheck_rule_boosts_only_if_drop_persists():
    p = ctrl(controller="recheck_rule")
    play(p, 3000)
    looks = [(a["look"], "rho" in a) for a in p.alarms]
    assert all(not boosted for look, boosted in looks if look == 1)
    p2 = ctrl(1e9)
    play(p2, 5000)
    p2.look, s = 2, p2.surprises()
    assert CONTROLLERS["recheck_rule"](p2) is None  # calm toy stream: no persistent drop
    s[p2.windows()[0]] -= 1.0  # force a large drop over the last 3k steps: the rule must boost
    p2.surprises = lambda start=0: s[start:]
    assert CONTROLLERS["recheck_rule"](p2) == {"rho": p2.boost_rho, "length": p2.boost_length}


def test_llm_cache_hit_makes_no_api_call_and_rerun_is_identical(fake):
    p = ctrl(controller="llm", llm=LLM)
    first = play(p, 1500)
    calls = fake.calls
    assert calls == len(p.alarms) > 0
    client._memo = None  # a new process: reload every cache file
    q = ctrl(controller="llm", llm=LLM)
    assert play(q, 1500) == first and fake.calls == calls  # all answers replayed
    lines = (client.CACHE / "test/seed1.jsonl").read_text().splitlines()
    assert len(lines) == calls and json.loads(lines[0])["cost"] == pytest.approx((1000 * 0.10 + 2000 * 0.50) / 1e6)


@pytest.mark.parametrize("action,boosted", [("forget_over_20k_steps", True), ("no_change", False)])
def test_llm_action_maps_to_menu(fake, action, boosted):
    fake.action = action
    p = ctrl(controller="llm", llm=LLM)
    run_until_alarm(p)
    assert ("rho" in p.alarms[0]) == boosted and p.alarms[0]["action"] == action
    if boosted:
        assert (p.rho, p.boost_end - p.alarms[0]["step"]) == (1 / 20_000, 20_000)


def test_refusal_is_no_change_and_spend_cap_stops(fake, monkeypatch):
    fake.stop = "refusal"
    p = ctrl(controller="llm", llm=LLM)
    run_until_alarm(p)
    assert "rho" not in p.alarms[0] and p.rho == p.base_rho
    monkeypatch.setattr(client, "CAP", 0.0)
    with pytest.raises(client.SpendCap):
        client.ask(LLM, {"x": 1}, client.CACHE / "test/other.jsonl")


def test_repeat_check_bypasses_cache_and_is_never_replayed(fake):
    client.ask(LLM, {"x": 1}, client.CACHE / "test/a.jsonl")
    client.ask(LLM, {"x": 1}, client.CACHE / "test/a.jsonl", use_cache=False)
    assert fake.calls == 2
    client._memo = None
    client.ask(LLM, {"x": 1}, client.CACHE / "test/a.jsonl")
    assert fake.calls == 2  # replayed from the normal entry


def test_placeholder_prompt_refused(fake):
    (client.PROMPTS / "test.txt").write_text("passes within about [N] steps")
    with pytest.raises(ValueError):
        client.ask(LLM, {"x": 1}, client.CACHE / "test/a.jsonl")


def test_probe_logs_summary_and_history_after_first_alarm():
    p = ctrl(controller="probe")
    play(p, 3000)
    logged = [json.loads(x) for x in p.diagnostics()["alarm_summary"]]
    assert len(logged) == len(p.alarms) >= 2 and logged[0]["history"] is None
    h = logged[1]["history"]
    assert set(h) == {"steps_since_previous", "last_action", "click_rate_change_since_previous"}
    assert h["last_action"] == "no_change" and h["steps_since_previous"] == p.alarms[1]["step"] - p.alarms[0]["step"]


def test_cached_answer_is_not_mutated_by_the_controller(fake):
    fake.action = "forget_over_20k_steps"
    p = ctrl(controller="llm", llm=LLM)
    run_until_alarm(p)
    assert all("rho" not in e["answer"] for e in client.cached().values())


def test_half_written_cache_line_is_skipped(fake):
    client.ask(LLM, {"x": 1}, client.CACHE / "test/a.jsonl")
    with (client.CACHE / "test/b.jsonl").open("w") as f:
        f.write('{"key": "abc", "cost": 1.0, "answ')  # another job mid-append
    assert client.spent() == pytest.approx((1000 * 0.10 + 2000 * 0.50) / 1e6)


# ---- Phase 6e: exploration periods (plan phase-6e.md §2, §7.1) ----

def test_learning_weight_held_at_base_gamma_while_exploring():
    p = ctrl(1e9, gamma=0.005)
    play(p, 50)
    x, av, _ = next(stream(1, seed=9))
    p.gamma = 0.2
    a = p.select(x, avail=av)
    k = av.sum()
    assert p._p_greedy(a) == pytest.approx(1 - 0.005 + 0.005 / k)  # not 1 - 0.2 + 0.2 / k
    p.gamma = p.base_gamma
    assert p._p_greedy(a) == p.last_probs[a]


def test_gamma_period_raises_then_restores_and_pauses_ph(monkeypatch):
    monkeypatch.setitem(CONTROLLERS, "explore", lambda p: {"gamma": 0.2, "gamma_length": 100, "action": "no_change"})
    p = ctrl(controller="explore", gamma=0.005)
    run_until_alarm(p)
    t0, gammas, fed = p.alarms[0]["step"], {}, []
    p.ph = SimpleNamespace(drift_detected=False, update=fed.append)
    for x, av, click in stream(150, seed=3):
        a = p.select(x, avail=av)
        gammas[p.t] = p.gamma
        p.update(x, a, int(click[a]))
    assert [gammas[t] for t in range(t0, t0 + 100)] == [0.2] * 100 and gammas[t0 + 100] == 0.005
    assert fed == [] and not isinstance(p.ph, SimpleNamespace) and p.rho == p.base_rho  # paused, restarted, rho untouched
    assert p.alarms[0]["gamma"] == 0.2 and p.prev["action"] == "no_change"


def test_recheck_with_exploration_ends_before_second_look(monkeypatch):
    seen = []

    def explore_then_look(p):
        seen.append((p.look, p.gamma))
        return {"recheck": 50, "gamma": 0.2, "gamma_length": 50, "action": "recheck_in_3k_steps"} if p.look == 1 else None
    monkeypatch.setitem(CONTROLLERS, "rx", explore_then_look)
    p = ctrl(controller="rx", gamma=0.005)
    run_until_alarm(p)
    for x, av, click in stream(60, seed=4):
        a = p.select(x, avail=av)
        p.update(x, a, int(click[a]))
    assert seen[:2] == [(1, 0.005), (2, 0.005)]  # gamma restored on the same step, before look 2
    assert p.alarms[1]["look"] == 2 and p.alarms[1]["step"] == p.alarms[0]["step"] + 50


def test_noforget_llm_never_fades_or_boosts(fake):
    fake.action = "explore_more_for_10k_steps"
    p = ctrl(controller="llm", rho=0.0, llm={**LLM, "menu": "noforget"})
    w0 = p.net.W1.copy()
    play(p, 3000)
    assert p.base_rho == 0 and all("rho" not in e for e in p.alarms) and all(e.get("gamma") == 0.2 for e in p.alarms)
    assert p.alarms[0]["action"] == "explore_more_for_10k_steps" and not np.array_equal(p.net.W1, w0)  # it still learns


def test_explore_menu_maps_explore_more_to_action_length_and_history(fake):
    fake.action, fake.extra = "forget_over_20k_steps", {"explore_more": True}
    p = ctrl(controller="llm", llm={**LLM, "menu": "explore"})
    run_until_alarm(p)
    e = p.alarms[0]
    assert (e["rho"], e["gamma"], p.boost_end - e["step"]) == (1 / 20_000, 0.2, 20_000)
    assert p.prev["action"] == "forget_over_20k_steps + explore_more" and "explored_share" in p.summary()


def test_schema_per_menu_and_refusal_leaves_gamma(fake):
    assert not client.valid({"label": "unsure", "action": "forget_over_10k_steps", "reason": "x"}, "noforget")
    assert not client.valid({"label": "unsure", "action": "no_change", "reason": "x"}, "explore")  # explore_more required
    fake.action = "forget_over_10k_steps"  # not in the noforget menu -> invalid -> no change
    p = ctrl(controller="llm", rho=0.0, llm={**LLM, "menu": "noforget"})
    run_until_alarm(p)
    assert "gamma" not in p.alarms[0] and p.gamma == p.base_gamma
    assert "explored_share" not in ctrl().summary()  # 6d inputs unchanged


def test_base_menu_cache_key_unchanged(fake):
    client.ask(LLM, {"x": 1}, client.CACHE / "test/a.jsonl")
    client.ask({**LLM, "menu": "base"}, {"x": 1}, client.CACHE / "test/a.jsonl")
    client.ask({**LLM, "menu": "explore"}, {"x": 1}, client.CACHE / "test/a.jsonl")
    assert fake.calls == 2  # base = no menu (6d keys kept); explore = a new key


def test_6e_shifted_run_replays_calm_twin_and_logs_gamma(fake):
    fake.action, fake.extra = "no_change", {"explore_more": True}
    cfg = {**LLM, "menu": "explore"}
    p = ctrl(controller="llm", llm=cfg)
    first = play(p, 1500)
    calls = fake.calls
    assert calls > 0 and np.all(p.diagnostics()["alarm_gamma"] == 0.2)  # every decision explored, logged
    client._memo = None  # a new process (the E4 job): reload every cache file
    q = ctrl(controller="llm", llm={**cfg, "cache": "test_e4"})  # different cache file, same inputs
    assert play(q, 1500) == first and fake.calls == calls  # replayed from the twin's answers, no new calls


# --- 6g (plan phase-6g-category-check.md): first-look wait, check action, placeholders --------------------------------------

def test_first_wait_delays_look_1_feeds_no_ph_and_logs_alarm_step(monkeypatch):
    calls = []
    monkeypatch.setitem(CONTROLLERS, "rec", lambda p: calls.append((p.t, p.look)) or ({"recheck": 40} if p.look == 1 else None))
    p = ctrl(controller="rec", first_wait=50)
    for x, av, click in stream(3000):
        a = p.select(x, avail=av)
        p.update(x, a, int(click[a]))
        if p.wait_at:
            break
    t_alarm, fed = p.t, []
    p.ph = SimpleNamespace(drift_detected=False, update=fed.append)
    for x, av, click in stream(100, seed=5):
        a = p.select(x, avail=av)
        p.update(x, a, int(click[a]))
    assert calls[:2] == [(t_alarm + 50, 1), (t_alarm + 90, 2)]  # look 1 after the wait; a recheck is still allowed there
    assert [e["alarm_at"] for e in p.alarms[:2]] == [t_alarm, t_alarm] and fed == []  # nothing fed during wait or recheck


def test_first_wait_zero_logs_alarm_at_equal_to_step(monkeypatch):
    monkeypatch.setitem(CONTROLLERS, "none", lambda p: None)
    p = ctrl(controller="none")
    play(p, 3000)
    assert p.alarms and all(e["alarm_at"] == e["step"] for e in p.alarms)
    assert (p.diagnostics()["alarm_at"] == p.diagnostics()["alarm_steps"]).all()


def test_check_raises_gamma_for_the_wait_then_look_2_and_check_on_look_2_is_no_change(fake):
    fake.action = "check_other_arms_in_3k_steps"
    p = ctrl(controller="llm", gamma=0.005, recheck_after=60, llm={**LLM, "menu": "check"})
    run_until_alarm(p)
    t0, gammas = p.alarms[0]["step"], {}
    assert p.alarms[0]["gamma"] == 0.2 and p.recheck_at == t0 + 60
    for x, av, click in stream(80, seed=4):
        a = p.select(x, avail=av)
        gammas[p.t] = p.gamma
        p.update(x, a, int(click[a]))
    assert [gammas[t] for t in range(t0, t0 + 60)] == [0.2] * 60 and gammas[t0 + 60] == 0.005
    e2 = p.alarms[1]
    assert e2["look"] == 2 and "gamma" not in e2 and "rho" not in e2 and p.prev["action"] == "no_change"
    assert "explored_share" in p.summary()


def test_wait_menu_rejects_check_and_has_6d_inputs(fake):
    ok = {"label": "unsure", "action": "check_other_arms_in_3k_steps", "reason": "x"}
    assert client.valid(ok, "check") and not client.valid(ok, "wait")
    fake.action = "check_other_arms_in_3k_steps"  # not in the wait menu -> invalid -> no change
    p = ctrl(controller="llm", gamma=0.005, llm={**LLM, "menu": "wait"})
    run_until_alarm(p)
    assert "gamma" not in p.alarms[0] and p.recheck_at == 0 and set(p.summary()) == ALLOWED


@pytest.mark.parametrize("ph", ["[K]", "[A]", "[W]", "[C]"])
def test_any_capital_placeholder_refused(fake, ph):
    (client.PROMPTS / "test.txt").write_text(f"about {ph} arms")
    with pytest.raises(ValueError):
        client.ask(LLM, {"x": 1}, client.CACHE / "test/a.jsonl")


def test_check_probe_logs_both_looks_and_never_boosts():
    p = ctrl(controller="check_probe", gamma=0.005, first_wait=30, recheck_after=30)
    play(p, 3000)
    looks = [e["look"] for e in p.alarms]
    assert looks[:2] == [1, 2] and all("rho" not in e for e in p.alarms) and p.alarms[0]["gamma"] == 0.2
    assert all(json.loads(e["summary"])["look"] == e["look"] for e in p.alarms)
