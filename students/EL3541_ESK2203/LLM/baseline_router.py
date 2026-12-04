import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

MODEL_POOL = [
  {
    "name": "Qwen/Qwen2.5-Math-1.5B-Instruct",
    "description": "1.5B math specialist and solves English and Chinese math problems step by step using both Chain-of-Thought (CoT) and Tool-integrated Reasoning (TIR). CoT enhances the reasoning capabilities and TIR reinforces computational accuracy and handling complex mathematical or algorithmic reasoning tasks, such as finding the roots of a quadratic equation or computing the eigenvalues of a matrix. TIR can further improve the mdoel's proficiency in precise computation, symbolic manipulation, and algorithmic manipulation.",
    "price": 0.02
  },
  {
    "name": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "description": "1.5B code specialist that is strong at code generation, reasoning, and fixing, with some math and general competencies.",
    "price": 0.02
  },
  {
    "name": "google/gemma-2-2b-it",
    "description": "2.6B general-purpose model from Google. Text-to-Text, decoder-only large language models, available in English, with open weights for both pre-trained variants and instruction-tuned variants. Bets suited to quesiton answering, summarization and reasoning.",
    "price": 0.03
  },
]

BASELINE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"

MAX_REQUEST_CHARS = 4000  # longer requests are cut, to bound the routing call's host
LETTERS = "ABCDEFGHIJ"

TEMPLATE = """You are routing a user reqeust toone of these language models:

{options}

Pick the model that is most likely to answer the request correctly. If more than one model islikel to
be correct, pick the cheapest of them.

Request:
\"\"\"
{request}
\"\"\"

Answer with only the letter of the model."""

# building the routing prompt

def check_model_pool(model_pool):
  for k, c in enumerate(model_pool):
    if c["name"].startswith("<") or c["price"] is None:
      raise ValueError(f"Fill in MODEL_POOL[{k}] (name, description, price) before running.")
  if len(model_pool) > len(LETTERS):
    raise ValueError(f"At most {len(LETTERS)} models in model_pool are supported.")

def build_router_prompt(request, model_pool, max_chars = MAX_REQUEST_CHARS):
  if len(request) > max_chars:
    request = request[:max_chars] + " ..."
  options = "\n".join(
    f"{LETTERS[k]}) {c['name']}: {c['description']} Price: ${c['price']:.2f} per 1M output tokens."
    for k, c in enumerate(model_pool)
  )

  return TEMPLATE.format(options = options, request = request)

# scoring with a Hugging Face model
def encode_chat(tokenizer, text, return_tensors):
  messages = [{"role": "user", "content": text}]

  # return_dict = True gives the same output type in transformers 4.x and 5.x
  return tokenizer.apply_chat_template(
    messages,
    add_generation_prompt = True,
    return_dict = True,
    return_tensors = return_tensors,
  )

def letter_token_ids(tokenizer, letters):
  ids = []
  for letter in letters:
    tok = tokenizer.encode(letter, add_special_tokens = False)
    if len(tok) != 1:
      raise ValueError(f"'{letter}' is not a single token for this tokenizer: {tok}")
    ids.append(tok[0])
  return ids

def make_hf_scorer(model_name, n_options):
  """Returns score(text) -> (probabilities over the n_options letters, input token count)."""
  import torch
  from transformers import AutoModelForCausalLM, AutoTokenizer

  device = "cuda" if torch.cuda.is_available() else "cpu"
  dtype = torch.float16 if device == "cuda" else torch.float32
  tokenizer = AutoTokenizer.from_pretrained(model_name)
  model = AutoModelForCausalLM.from_pretrained(model_name, dtype = dtype).to(device)
  model.eval()
  option_ids = letter_token_ids(tokenizer, LETTERS[:n_options])

  def score(text):
    enc = encode_chat(tokenizer, text, return_tensors = "pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
      next_token_logits = model(**enc).logits[0, -1]
      option_logits = next_token_logits[option_ids].float()
      if not torch.isfinite(option_logits).all():
        raise RuntimeError("Router returned NaN/inf scores (likely fp16 overflow). "
                          "Stop and check before saving any picks.")
      probs = torch.softmax(option_logits, dim = 0)
      return probs.cpu().numpy(), int(enc["input_ids"].shape[1])
    
  return score

# routing every prompt
def route_all(prompts, model_pool, score, max_chars = MAX_REQUEST_CHARS):
  rows = []
  for i, (pid, text) in enumerate(zip(prompts["id"], prompts["prompt"])):
    probs, n_tokens = score(build_router_prompt(text, model_pool, max_chars))
    row = {"id": pid, "pick": int(np.argmax(probs)), "router_tokens": n_tokens}
    for k, p in enumerate(probs):
      row[f"p_{k}"] = float(p)
    rows.append(row)
    if (i + 1) % 100 == 0:
      print(f"  routed {i + 1}/{len(prompts)}")
  
  return pd.DataFrame(rows)

def file_sha256(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_picks(picks, out_path, meta):
  out_path = Path(out_path)
  out_path.parent.mkdir(parents = True, exist_ok = True)
  picks.to_parquet(out_path, index = False)
  out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent = 2))

def load_picks(path, ids = None):
  """Returns (picks, meta). picks[i]is the arm chosen for prompt row i.
  Pass ids = prompts["id"] to check the rows line up with prompts.parquet."""

  path = Path(path)
  df = pd.read_parquet(path)
  meta = json.loads(path.with_suffix(".meta.json").read_text())
  if ids is not None:
    ids = list(ids)
    if df["id"].tolist() != ids:
      raise ValueError(f"{path} does not match the prompt ids. Re-run baseline_router.py "
                      "on the current prompt.parquet.")
  
  return df["pick"].to_numpy(), meta

# router interface used by the experiment loop
class PromptedLMRouter:
  """Replays chached picks in stream order.  update() does nothing: this router never learns.
  stream_picks[t] is the pick for the t-th prompt of the stream"""
  
  def __init__(self, stream_picks):
    self.stream_picks = np.asarray(stream_picks)
    self.t = 0

  def select(self, x):
    a = int(self.stream_picks[self.t])  # the embedding (x) is ignored
    self.t += 1
    return a
  
  def update(self, a, r):
    pass
  
# script entry point
def main(argv = None):
  parser = argparse.ArgumentParser(description = "Prompted-LLM baseline router: compute and cahe picks.")
  parser.add_argument("--prompts", default = "data/prompts.parquet")
  parser.add_argument("--out", default = None,
                      help = "defualt: data/router_picks.parquet (data/router_picks_pilot.parquet with -- limit)")
  parser.add_argument("--router-model", default = BASELINE_MODEL)
  parser.add_argument("--limit", type = int, default = None,
                      help = "pilot run on about this many prompts, split evenly across domains")
  parser.add_argument("--prices", default = None,
                      help = "comma-separated prices that replace MODEL_POOL's prices, e.g. for price drift")
  args = parser.parse_args(argv)

  model_pool = [dict(c) for c in MODEL_POOL]
  if args.prices is not None:
    prices = [float(p) for p in args.prices.split(",")]
    if len(prices) != len(model_pool):
      raise ValueError(f"--prices needs {len(model_pool)} values, got {len(prices)}")
    for c, p in zip(model_pool, prices):
      c["price"] = p

  check_model_pool(model_pool)

  prompts = pd.read_parquet(args.prompts)
  if args.limit is not None:
    per_domain = math.ceil(args.limit / prompts["domain"].nunique())
    prompts = prompts.groupby("domain", sort = False).head(per_domain)
  out = args.out or ("data/router_picks_pilot.parquet" if args.limit else "data/router_picks.parquet")

  print("Example routing prompt:\n" + "-" * 60)
  print(build_router_prompt(prompts["prompt"].iloc[0], model_pool))
  print("-" * 60)

  print(f"Loading router LLM {args.router_model} ..")
  score = make_hf_scorer(args.router_model, len(model_pool))
  picks = route_all(prompts, model_pool, score)

  meta = {
    "router model": args.router_model,
    "model_pool": model_pool,
    "template": TEMPLATE,
    "max_request_chars": MAX_REQUEST_CHARS,
    "prompts_file": str(args.prompts),
    "prompts_sha256": file_sha256(args.prompts),
    "n": len(picks),
    "pilot": args.limit is not None,
    "created": datetime.date.today().isoformat(),
  }
  save_picks(picks, out, meta)

  names = {k: c["name"] for k, c in enumerate(model_pool)}
  summary = pd.crosstab(prompts["domain"].to_numpy(), picks["pick"].map(names).to_numpy(),
                        rownames = ["domain"], colnames = ["pick"])
  print(f"\nSaved {len(picks)} picks to {out}")
  print("\nPicks per domain:")
  print(summary.to_string())
  prob_cols = [f"p_{k}" for k in range(len(model_pool))]
  print(f"\nMean confidence of the pick: {picks[prob_cols].max(axis = 1).mean():.2f}")
  print(f"Mean router input tokens:   {picks['router_tokens'].mean():.0f}")

if __name__ == "__main__":
  main()






