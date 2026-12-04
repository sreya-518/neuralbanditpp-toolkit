import argparse
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd

DOMAINS = ["math", "coding", "qa"]
SCENARIOS = ["none", "task_mix", "regression", "price"]

@dataclass
class Stream:
  order: np.ndarray
  Q: np.ndarray
  C: np.ndarray
  w: np.ndarray
  meta: dict = field(default_factory = dict)

  def save(self, path, prompt_ids):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    np.savez(path, order = self.order, Q = self.Q, C = self.C, w = self.w,
            ids = np.asarray(prompt_ids, dtype = str)[self.order])
    path.with_suffix(".meta.json").write_text(json.dumps(self.meta, indent = 2))
  
def load_stream(path, prompt_ids = None):
  """load a svaed strea. pass prompts["id"] to catch a stream built from a different prompts.parquet"""

  path = Path(path)
  f = np.load(path)
  meta = json.loads(path.with_suffix(".meta.json").read_text())
  s = Stream(f["order"], f["Q"], f["C"], f["w"], meta)
  if prompt_ids is not None and not np.array_equal(np.asarray(prompt_ids, dtype = str)[s.order], f["ids"]):
    raise ValueError(f"{path} was built from a different prompts.parquet. Re-run drift_injector.py")
  return s

# building the stream

def ramp(horizon, t0, width = 0):
  """drift weight per step: 0 before t0, then 1 (abrupt) or a linear rise over width steps (gradual)"""

  t = np.arange(horizon)
  if width <= 0:
    return (t >= t0).astype(float)
  return np.clip((t - t0 + 1) / width, 0, 1)

def mix_vector(weights):
  w = np.asarray(weights, dtype = float)
  if w.shape != (len(DOMAINS),) or (w < 0).any() or w.sum() == 0:
    raise ValueError(f"a domain mix needs {len(DOMAINS)} non-negative weights ({','.join(DOMAINS)}), got {weights}")
  return w / w.sum()

def make_order(domains, w, before = None, after = None, rng = None):
  """prompts.parquet row for each step.

  with no mix given, every prompt is shown once per pass, in random order. otherwise step t draws its
  domain from (1 - w[t]) * before + w[t] * after and takes the next prompt of that domain. a domain's
  prompts are reshuffled and resued once they run out. before = None means the dataset's own mix."""

  domains, horizon = np.asarray(domains), len(w)
  rng = rng or np.random.default_rng(0)
  if before is None and after is None:
    passes = -(-horizon // len(domains))
    return np.concatenate([rng.permutation(len(domains)) for _ in range(passes)])[:horizon]

  before = np.array([(domains == d).mean() for d in DOMAINS]) if before is None else mix_vector(before)
  after = before if after is None else mix_vector(after)
  queues = [[] for _ in DOMAINS]
  order = np.empty(horizon, dtype = int)
  for t in range(horizon):
    k = rng.choice(len(DOMAINS), p = (1 - w[t]) * before + w[t] * after)
    if not queues[k]:
      rows = np.flatnonzero(domains == DOMAINS[k])
      if len(rows) == 0:
        raise ValueError(f"the mix asks for {DOMAINS[k]} prompts but there are none")
      queues[k] = list(rng.permutation(rows))
    order[t] = queues[k].pop()
  return order
  
# injecting drift

def inject(Q, C, domains, scenario = "none", t0 = None, width = 0, horizon = None,
            target = None, source = None, factor = 1.0, before = None, after = None, seed = 0):
  """return a Stream: the prompt order plus per-step copies of Q and C with the drife applied"""

  Q, C, domains = np.asarray(Q, dtype = float), np.asarray(C, dtype = float), np.asarray(domains)
  if Q.ndim != 2 or Q.shape != C.shape or len(domains) != len(Q):
    raise ValueError(f"Q {Q.shape}, C{C.shape} and domains ({len(domains)}) must be n x K, n x K and n")
  if scenario not in SCENARIOS:
    raise ValueError(f"scenario must be one of {SCENARIOS}, got {scenario!r}")
  
  n, K = Q.shape
  horizon = n if horizon is None else horizon
  t0 = horizon // 2 if t0 is None else t0

  if scenario in ("regression", "price") and target not in range(K):
    raise ValueError(f"{scenario} needs target = an arm in 0..{K - 1}")
  if scenario == "regression" and (source not in range(K) or source == target):
    raise ValueError(f"regression needs source = an arm in 0..{K - 1} other than the target")
  if scenario == "price" and factor <= 0:
    raise ValueError("price needs factor > 0")
  if scenario == "task_mix" and after is None:
    raise ValueError("task_mix needs an after mix")
  
  rng = np.random.default_rng(seed)
  w = np.zeros(horizon) if scenario == "none" else ramp(horizon, t0, width)
  order = make_order(domains, w, before, after if scenario == "task_mix" else before, rng)
  Qs, Cs = Q[order], C[order] # indexing makes copies, so the table itself is never edited

  if scenario == "regression":
    hit = rng.random(horizon) < w
    Qs[hit, target] = Qs[hit, source]
  elif scenario == "price":
    Cs[:, target] *= 1 + (factor - 1) * w

  meta = {"scenario": scenario, "horizon": horizon, "t0": t0, "width": width, "seed": seed,
          "target": target, "source": source, "factor": factor,
          "before": None if before is None else mix_vector(before).tolist(),
          "after": None if after is None else mix_vector(after).tolist()}
  return Stream(order, Qs, Cs, w, meta)

def stream_picks(stream, picks, picks_after = None):
  """per-step picks for baseline LLM. picks are per prompt row, as load_picks() returns them.
  for price drift, pass picks_afer from baseline_router.py --prices <new prices>: they are used
  once the drift is at least half way in, sothe baseline sees the new prices too."""

  out = np.asarray(picks)[stream.order]
  if picks_after is not None:
    late = stream.w >= 0.5
    out[late] = np.asarray(picks_after)[stream.order][late]
  return out

# outcome tables

def load_outcomes(path, prompt_ids):
  """Q and C from an .npz with keys ids, Q, C (rows in any order), returned in prompts.parquet order"""

  f = np.load(path)
  pos = {pid: i for i, pid in enumerate(f["ids"].tolist())}
  missing = [p for p in prompt_ids if p not in pos]
  if missing:
    raise ValueError(f"{len(missing)} prompts have no outcomes in {path}, e.g. {missing[:3]}")
  idx = np.array([pos[p] for p in prompt_ids])
  return f["Q"][idx], f["C"][idx]

# this is made up numbers for testing purposes
FAKE_ACC = np.array([[0.75, 0.45, 0.35],
                    [0.25, 0.55, 0.30],
                    [0.10, 0.15, 0.45]])
FAKE_TOKENS = {"math": 300, "coding": 200, "qa": 20}
FAKE_PRICES = np.array([0.02, 0.02, 0.03])

def fake_outcomes(domains, seed = 0):
  rng = np.random.default_rng(seed)
  k = np.array([DOMAINS.index(d) for d in domains])
  Q = (rng.random((len(k), len(FAKE_PRICES))) < FAKE_ACC[k]). astype(float)
  tokens = rng.poisson([FAKE_TOKENS[d] for d in domains], size = (len(FAKE_PRICES), len(k))).T + 1
  return Q, tokens * FAKE_PRICES / 1e6

# checking stream
def summarize(stream, domains):
  """mean correctness and cost per arm, and the domain mix, before / during / after the drift"""

  dom = np.asarray(domains)[stream.order]
  K = stream.Q.shape[1]
  phases = {"before": stream.w == 0, "ramp": (stream.w > 0) & (stream.w < 1), "after": stream.w == 1}
  rows = []
  for name, m in phases.items():
    if m.any():
      row = {"phase": name, "steps": int(m.sum())}
      row.update({f"Q_{k}": stream.Q[m, k].mean() for k in range(K)})
      row.update({f"C_{k}": stream.C[m, k].mean() for k in range(K)})
      row.update({d: (dom[m] == d).mean() for d in DOMAINS})
      rows.append(row)
  return pd.DataFrame(rows)

# script entry point

def parse_mix(s):
  return None if s is None else [float(v) for v in s.split(",")]

def main(argv = None):
  p = argparse.ArgumentParser(description = "Build a prompt stream with injected drift and save it.")
  p.add_argument("--prompts", default = "data/prompts.parquet")
  src = p.add_mutually_exclusive_group(required = True)
  src.add_argument("--outcomes", help = ".npz with ids, Q, C (the graded outcome table)")
  src.add_argument("--fake", action = "store_true", help = "use a made-up outcome table, for testing")
  p.add_argument("--scenario", choices = SCENARIOS, default = "none")
  p.add_argument("--horizon", type = int, default = None, help = "stream length (default: number of prompts)")
  p.add_argument("--t0", type = int, default = None, help = "step where thedrift starts (defult: horizon // 2)")
  p.add_argument("--width", type = int, default = 0, help = "steps the drift takes to ramp in (0 = abrupt)")
  p.add_argument("--target", type = int, help = "arm that changes (regression, price)")
  p.add_argument("--source", type = int, help = "arm whose correctness the target copies (regression)")
  p.add_argument("--factor", type = float, default = 1.0, help = "cost multipler for the target (price)")
  p.add_argument("--before", help = "domain mix before the drift as math,coding,qa weights, e.g. 1,0,0")
  p.add_argument("--after", help = "domain mix after the drift (task_mix), e.g. 0,1,0")
  p.add_argument("--seed", type = int, default = 0)
  p.add_argument("--out", default = None, help = "default: data/streams/<scenario>_seed<seed>.npz")
  a = p.parse_args(argv)

  prompts = pd.read_parquet(a.prompts)
  Q, C = fake_outcomes(prompts["domain"]) if a.fake else load_outcomes(a.outcomes, prompts["id"])
  s = inject(Q, C, prompts["domain"], a.scenario, a.t0, a.width, a.horizon, a.target, a.source,
              a.factor, parse_mix(a.before), parse_mix(a.after), a.seed)
  s.meta.update(prompts_file = a.prompts, outcomes = "fake" if a.fake else a.outcomes,
                prompts_sha256 = hashlib.sha256(Path(a.prompts).read_bytes()).hexdigest())
  
  out = a.out or f"data/streams/{'fake_' if a.fake else''}{a.scenario}_seed{a.seed}.npz"
  s.save(out, prompts["id"])
  print(summarize(s, prompts["domain"]).to_string(index = False, float_format = lambda v: f"{v:.3g}"))
  print(f"\nSaved {len(s.order)} steps -> {out}")

if __name__ == "__main__":
  main()
    










