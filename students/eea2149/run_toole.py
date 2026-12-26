"""
One-command reproduction of the ToolE / Qwen2.5-1.5B experiments (Sections 4-5 of the paper).

    python run_toole.py                         # everything, 4 seeds, 100k rounds (~10-12 GPU hours on an A100)
    python run_toole.py --exp frozen linucb     # only some experiments
    python run_toole.py --quick                 # smoke test: 2k rounds, 1 seed, tiny supervised runs (~10 min)
    python make_paper_figures.py --runs results/runs --out figures   # figures + table numbers

Experiments (--exp):
    frozen      frozen encoder + epsilon-greedy head, stationary          -> frozen_B4_100k_s{seed}
    lora        plain online LoRA + epsilon-greedy, stationary            -> lora_plain_100k_s{seed}
    lora_warm   online LoRA with a 10k-round head warm-up, stationary     -> lora_warm10k_100k_s{seed}
    linucb      LinUCB on PCA-128 frozen features, stationary             -> linucb_100k_s{seed}
    drift       40 new tools appear at round 50k, for all four methods    -> drift_{frozen,lora,lora_warm10k,linucb}_s{seed}
    supervised  supervised ceilings: frozen CE/MSE, LoRA CE (lr 1e-4, 1e-5) -> sup_*_s42
    k10         10 most frequent tools: supervised ceiling + frozen bandit -> k10_*

The code is the notebook code from the paper, collected into one file; logs are saved as .pt files
in --out (default results/runs). Finished runs are skipped, so the script can be restarted.
"""
import argparse
import os
import subprocess
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
SEEDS = [42, 0, 1, 2]
N_NEW = 40                     # tools hidden until the drift

# globals filled in by setup() (the code mirrors the notebook, which used globals)
model = tokenizer = base = None
train_texts = test_texts = None
X_tr = X_te = y_tr = y_te = mu = sd = None
K = None
OUT = None
dev = None


# --------------------------------------------------------------------------- setup
def load_toole(metatool_dir):
    """ToolE from the MetaTool benchmark: tools with >= 40 queries -> 198 tools,
    stratified 80/20 split with random_state=42 (16,481 train / 4,121 test)."""
    csv = os.path.join(metatool_dir, "dataset", "data", "all_clean_data.csv")
    if not os.path.exists(csv):
        print("cloning MetaTool ...")
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/HowieHwong/MetaTool.git", metatool_dir], check=True)
    df = pd.read_csv(csv)
    counts = df["Tool"].value_counts()
    df = df[df["Tool"].isin(counts[counts >= 40].index)].copy()
    tools = sorted(df["Tool"].unique())
    tool_to_id = {t: i for i, t in enumerate(tools)}
    texts = df["Query"].tolist()
    labels = [tool_to_id[t] for t in df["Tool"]]
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42, stratify=labels)
    return ([texts[i] for i in tr], [labels[i] for i in tr],
            [texts[i] for i in te], [labels[i] for i in te], len(tools))


def pick_dtype(arg):
    if arg != "auto":
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[arg]
    # the paper used bfloat16 (A100); GPUs without fast bf16 (e.g. T4) fall back to float32
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def mean_pool(hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


def get_lora_embeddings_batch(batch_texts, max_length=256):
    inputs = tokenizer(batch_texts, return_tensors="pt", padding=True,
                       truncation=True, max_length=max_length).to(model.device)
    hidden = base(**inputs, use_cache=False).last_hidden_state
    return mean_pool(hidden, inputs["attention_mask"]).float()          # (B, 1536)


@torch.no_grad()
def cache_frozen(texts_subset, bs=64):
    with model.disable_adapter():
        embs = [get_lora_embeddings_batch(texts_subset[s:s + bs])
                for s in range(0, len(texts_subset), bs)]
    return torch.cat(embs)


def setup(args):
    global model, tokenizer, base, train_texts, test_texts, X_tr, X_te, y_tr, y_te, mu, sd, K, dev
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    train_texts, train_labels, test_texts, test_labels, K = load_toole(args.metatool)
    print(f"ToolE: {len(train_texts)} train / {len(test_texts)} test queries, K = {K}")

    dtype = pick_dtype(args.dtype)
    print("model dtype:", dtype)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype, device_map="auto")
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                             target_modules=["q_proj", "v_proj"], bias="none"))
    model.print_trainable_parameters()
    base = model.base_model.model.model                     # Qwen2Model, skips the vocab head
    dev = model.device

    cache_path = os.path.join(OUT, "frozen_cache.pt")
    if os.path.exists(cache_path):
        c = torch.load(cache_path, map_location=dev)
        X_tr, X_te, mu, sd = c["X_tr"], c["X_te"], c["mu"], c["sd"]
        print("loaded cached frozen embeddings")
    else:
        t0 = time.time()
        H_tr = cache_frozen(train_texts)
        mu, sd = H_tr.mean(0), H_tr.std(0) + 1e-6           # fixed, from frozen train embeddings
        X_tr = (H_tr - mu) / sd
        X_te = (cache_frozen(test_texts) - mu) / sd
        torch.save({"X_tr": X_tr.cpu(), "X_te": X_te.cpu(), "mu": mu.cpu(), "sd": sd.cpu(),
                    "dtype": str(dtype)}, cache_path)
        print(f"cached frozen embeddings in {(time.time() - t0) / 60:.1f} min")
    y_tr = torch.tensor(train_labels, device=dev)
    y_te = torch.tensor(test_labels, device=dev)
    model.train()


def save(log, name):
    torch.save(log, os.path.join(OUT, f"{name}.pt"))
    print(f"saved {name}  ({log.get('seconds', 0) / 60:.1f} min)", flush=True)


def done(name):
    if os.path.exists(os.path.join(OUT, f"{name}.pt")):
        print(f"skip {name} (exists)")
        return True
    return False


# --------------------------------------------------------------------------- head + reset
class BanditHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_actions):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_actions)
        with torch.no_grad():
            self.fc2.bias.fill_(-torch.log(torch.tensor(num_actions - 1.0)))

    def forward(self, x):
        return self.fc2(torch.sigmoid(self.fc1(self.norm(x))))


def reset_run(seed, head_lr, lora_lr):
    torch.manual_seed(seed)
    for m in model.modules():                               # LoRA back to B = 0 (= frozen model)
        if hasattr(m, "reset_lora_parameters"):
            m.reset_lora_parameters("default", True)
    assert sum(p.abs().sum().item() for n, p in model.named_parameters() if "lora_B" in n) == 0
    head = BanditHead(1536, 256, K).to(dev)
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam([{"params": head.parameters(), "lr": head_lr},
                            {"params": lora_params, "lr": lora_lr}])
    model.train(); head.train()
    return head, opt, lora_params


@torch.no_grad()
def heldout_acc(head, bs=64):
    model.eval(); head.eval()
    correct = 0
    for s in range(0, len(test_texts), bs):
        x = (get_lora_embeddings_batch(test_texts[s:s + bs]) - mu) / sd
        correct += (head(x).argmax(1) == y_te[s:s + bs]).sum().item()
    model.train(); head.train()
    return correct / len(test_texts)


# --------------------------------------------------------------------------- stationary bandits
def run_lora(name, seed=42, n_rounds=100_000, B=4, gamma=0.05, head_lr=1e-3, lora_lr=1e-5,
             lora_every=4, eval_every=10_000, warmup_rounds=0):
    if done(name): return
    head, opt, lora_params = reset_run(seed, head_lr, lora_lr)
    rows = torch.arange(B, device=dev)
    rewards, heldout, step, rounds_done = [], [], 0, 0
    perm, pos = torch.randperm(len(train_texts)), 0
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    while rounds_done < n_rounds:
        if pos + B > len(perm):
            perm, pos = torch.randperm(len(train_texts)), 0
        idx = perm[pos:pos + B]; pos += B
        batch_texts = [train_texts[i] for i in idx.tolist()]
        y = y_tr[idx.to(dev)]
        update_lora = (rounds_done >= warmup_rounds) and (step % lora_every == 0)
        if update_lora:
            emb = get_lora_embeddings_batch(batch_texts)
        else:
            with torch.no_grad():
                emb = get_lora_embeddings_batch(batch_texts)
        scores = torch.sigmoid(head((emb - mu) / sd))
        with torch.no_grad():
            probs = torch.full_like(scores, gamma / K)
            probs[rows, scores.argmax(1)] += 1 - gamma
            actions = torch.multinomial(probs, 1).squeeze(1)
            r = (actions == y).float()
            p_a = probs[rows, actions]
        loss = (0.5 * (scores[rows, actions] - r) ** 2 / p_a).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        if update_lora:
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        rewards.extend(r.tolist()); rounds_done += B; step += 1
        if rounds_done % eval_every == 0:
            acc = heldout_acc(head); heldout.append((rounds_done, acc))
            print(f"[{name}] round {rounds_done}: held-out {acc:.4f}, "
                  f"{rounds_done / (time.perf_counter() - t0):.0f} rounds/s", flush=True)
    save(dict(rewards=rewards, heldout=heldout, seconds=time.perf_counter() - t0,
              peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0,
              cfg=dict(seed=seed, B=B, gamma=gamma, head_lr=head_lr, lora_lr=lora_lr,
                       lora_every=lora_every, n_rounds=n_rounds, warmup_rounds=warmup_rounds)), name)


def run_frozen(name, seed=42, n_rounds=100_000, B=4, gamma=0.05, head_lr=1e-3, eval_every=10_000):
    if done(name): return
    torch.manual_seed(seed)
    head = BanditHead(1536, 256, K).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=head_lr)
    rows = torch.arange(B, device=dev)
    rewards, heldout, rounds_done = [], [], 0
    perm, pos = torch.randperm(len(X_tr)), 0
    t0 = time.perf_counter()
    while rounds_done < n_rounds:
        if pos + B > len(perm):
            perm, pos = torch.randperm(len(X_tr)), 0
        idx = perm[pos:pos + B].to(dev); pos += B
        scores = torch.sigmoid(head(X_tr[idx]))
        with torch.no_grad():
            probs = torch.full_like(scores, gamma / K)
            probs[rows, scores.argmax(1)] += 1 - gamma
            actions = torch.multinomial(probs, 1).squeeze(1)
            r = (actions == y_tr[idx]).float()
            p_a = probs[rows, actions]
        loss = (0.5 * (scores[rows, actions] - r) ** 2 / p_a).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        rewards.extend(r.tolist()); rounds_done += B
        if rounds_done % eval_every == 0:
            with torch.no_grad():
                acc = (head(X_te).argmax(1) == y_te).float().mean().item()
            heldout.append((rounds_done, acc))
            print(f"[{name}] round {rounds_done}: held-out {acc:.4f}", flush=True)
    save(dict(rewards=rewards, heldout=heldout, seconds=time.perf_counter() - t0,
              cfg=dict(seed=seed, B=B, gamma=gamma, head_lr=head_lr, n_rounds=n_rounds)), name)


# --------------------------------------------------------------------------- LinUCB
class LinUCB:
    def __init__(self, num_actions, context_dim, alpha=0.1):
        self.alpha = alpha
        self.A_inv = torch.eye(context_dim).repeat(num_actions, 1, 1)
        self.b = torch.zeros(num_actions, context_dim)
        self.theta = torch.zeros(num_actions, context_dim)

    def scores(self, X):
        bonus = torch.sqrt(torch.einsum("bi,kij,bj->bk", X, self.A_inv, X).clamp_min(0))
        return X @ self.theta.T + self.alpha * bonus

    def update(self, a, x, r):
        Ax = self.A_inv[a] @ x
        self.A_inv[a] -= torch.outer(Ax, Ax) / (1.0 + x @ Ax)
        self.b[a] += r * x
        self.theta[a] = self.A_inv[a] @ self.b[a]

    def greedy(self, X):
        return (X @ self.theta.T).argmax(1)


def pca_features():
    pca = PCA(n_components=128, random_state=42)                 # fit on training queries only
    Z_tr = torch.tensor(pca.fit_transform(X_tr.cpu().numpy()), dtype=torch.float32)
    Z_te = torch.tensor(pca.transform(X_te.cpu().numpy()), dtype=torch.float32)
    return F.normalize(Z_tr, dim=1), F.normalize(Z_te, dim=1)


def run_linucb(name, Z_tr, Z_te, seed=42, n_rounds=100_000, B=4, alpha=0.1, eval_every=10_000):
    if done(name): return
    torch.manual_seed(seed)
    lin = LinUCB(K, Z_tr.shape[1], alpha)
    y_trc, y_tec = y_tr.cpu(), y_te.cpu()
    rewards, heldout, rounds_done = [], [], 0
    perm, pos = torch.randperm(len(Z_tr)), 0
    t0 = time.perf_counter()
    while rounds_done < n_rounds:
        if pos + B > len(perm):
            perm, pos = torch.randperm(len(Z_tr)), 0
        idx = perm[pos:pos + B]; pos += B
        X, y = Z_tr[idx], y_trc[idx]
        actions = lin.scores(X).argmax(1)
        for x, a, t in zip(X, actions.tolist(), y.tolist()):
            r = 1.0 if a == t else 0.0
            rewards.append(r); lin.update(a, x, r)
        rounds_done += B
        if rounds_done % eval_every == 0:
            acc = (lin.greedy(Z_te) == y_tec).float().mean().item()
            heldout.append((rounds_done, acc))
            print(f"[{name}] round {rounds_done}: held-out {acc:.4f}", flush=True)
    save(dict(rewards=rewards, heldout=heldout, seconds=time.perf_counter() - t0,
              cfg=dict(seed=seed, n_rounds=n_rounds, B=B, alpha=alpha, d=Z_tr.shape[1])), name)


# --------------------------------------------------------------------------- drift (new tools)
def drift_setup():
    g = torch.Generator().manual_seed(0)
    new_tools = torch.randperm(K, generator=g)[:N_NEW].to(dev)
    new_mask = torch.zeros(K, dtype=torch.bool, device=dev); new_mask[new_tools] = True
    return new_mask


@torch.no_grad()
def eval_drift(head, use_lora, avail, te_new, bs=64):
    if use_lora:
        model.eval(); head.eval()
        logits = torch.cat([head((get_lora_embeddings_batch(test_texts[s:s + bs]) - mu) / sd)
                            for s in range(0, len(test_texts), bs)])
        model.train(); head.train()
    else:
        logits = head(X_te)
    correct = logits.masked_fill(~avail, -1e9).argmax(1) == y_te
    return correct[~te_new].float().mean().item(), correct[te_new].float().mean().item()


def run_drift(name, use_lora, new_mask, seed=42, T1=50_000, T2=50_000, B=4, gamma=0.05,
              head_lr=1e-3, lora_lr=1e-5, lora_every=4, eval_every=5000, warmup_rounds=0):
    if done(name): return
    if use_lora:
        head, opt, lora_params = reset_run(seed, head_lr, lora_lr)
    else:
        torch.manual_seed(seed)
        head = BanditHead(1536, 256, K).to(dev)
        opt = torch.optim.Adam(head.parameters(), lr=head_lr); lora_params = []
    old_tr_idx = torch.nonzero(~new_mask[y_tr]).squeeze(1)
    all_tr_idx = torch.arange(len(y_tr), device=dev)
    te_new = new_mask[y_te]
    rows = torch.arange(B, device=dev)
    avail = (~new_mask).clone(); pool = old_tr_idx
    perm, pos = pool[torch.randperm(len(pool), device=dev)], 0
    rewards, is_new_q, evals = [], [], []
    rounds_done, step, switched = 0, 0, False
    t0 = time.perf_counter()
    while rounds_done < T1 + T2:
        if not switched and rounds_done >= T1:
            avail[:] = True; pool = all_tr_idx; switched = True
            perm, pos = pool[torch.randperm(len(pool), device=dev)], 0
        if pos + B > len(perm):
            perm, pos = pool[torch.randperm(len(pool), device=dev)], 0
        idx = perm[pos:pos + B]; pos += B
        y = y_tr[idx]
        if use_lora:
            texts_b = [train_texts[i] for i in idx.tolist()]
            update_lora = (rounds_done >= warmup_rounds) and (step % lora_every == 0)
            if update_lora:
                emb = get_lora_embeddings_batch(texts_b)
            else:
                with torch.no_grad():
                    emb = get_lora_embeddings_batch(texts_b)
            x = (emb - mu) / sd
        else:
            update_lora = False; x = X_tr[idx]
        scores = torch.sigmoid(head(x))
        with torch.no_grad():
            probs = avail.float().unsqueeze(0).repeat(len(y), 1) * (gamma / avail.sum())
            greedy = scores.masked_fill(~avail, -1.0).argmax(1)
            probs[rows, greedy] += 1 - gamma
            a = torch.multinomial(probs, 1).squeeze(1)
            r = (a == y).float()
            p_a = probs[rows, a]
        loss = (0.5 * (scores[rows, a] - r) ** 2 / p_a).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        if update_lora:
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        rewards.extend(r.tolist()); is_new_q.extend(new_mask[y].tolist())
        rounds_done += B; step += 1
        if rounds_done % eval_every == 0:
            acc_old, acc_new = eval_drift(head, use_lora, avail, te_new)
            evals.append((rounds_done, acc_old, acc_new))
            print(f"[{name}] round {rounds_done}: old {acc_old:.4f}, new {acc_new:.4f}", flush=True)
    save(dict(rewards=rewards, is_new_q=is_new_q, evals=evals, seconds=time.perf_counter() - t0,
              cfg=dict(use_lora=use_lora, seed=seed, T1=T1, T2=T2, B=B, gamma=gamma,
                       head_lr=head_lr, lora_lr=lora_lr, lora_every=lora_every,
                       warmup_rounds=warmup_rounds, n_new=N_NEW)), name)


def run_linucb_drift(name, Z_tr, Z_te, new_mask, seed=42, T1=50_000, T2=50_000, B=4,
                     alpha=0.1, eval_every=5000):
    if done(name): return
    torch.manual_seed(seed)
    lin = LinUCB(K, Z_tr.shape[1], alpha)
    nm = new_mask.cpu(); y_trc, y_tec = y_tr.cpu(), y_te.cpu()
    old_idx = torch.nonzero(~nm[y_trc]).squeeze(1); all_idx = torch.arange(len(y_trc))
    te_new = nm[y_tec]
    avail = (~nm).clone(); pool = old_idx
    perm, pos = pool[torch.randperm(len(pool))], 0
    rewards, is_new_q, evals = [], [], []
    rounds_done, switched, t0 = 0, False, time.perf_counter()
    while rounds_done < T1 + T2:
        if not switched and rounds_done >= T1:
            avail[:] = True; pool = all_idx; switched = True
            perm, pos = pool[torch.randperm(len(pool))], 0
        if pos + B > len(perm):
            perm, pos = pool[torch.randperm(len(pool))], 0
        idx = perm[pos:pos + B]; pos += B
        X, y = Z_tr[idx], y_trc[idx]
        actions = lin.scores(X).masked_fill(~avail, -1e9).argmax(1)
        for x, a, t in zip(X, actions.tolist(), y.tolist()):
            r = 1.0 if a == t else 0.0
            rewards.append(r); is_new_q.append(bool(nm[t])); lin.update(a, x, r)
        rounds_done += B
        if rounds_done % eval_every == 0:
            correct = (Z_te @ lin.theta.T).masked_fill(~avail, -1e9).argmax(1) == y_tec
            evals.append((rounds_done, correct[~te_new].float().mean().item(),
                          correct[te_new].float().mean().item()))
    save(dict(rewards=rewards, is_new_q=is_new_q, evals=evals, seconds=time.perf_counter() - t0,
              cfg=dict(method="linucb", seed=seed, T1=T1, T2=T2, B=B, alpha=alpha, n_new=N_NEW)), name)


# --------------------------------------------------------------------------- supervised ceilings
def sup_loss(logits, y, kind):
    if kind == "ce":
        return F.cross_entropy(logits, y)
    return 0.5 * ((torch.sigmoid(logits) - F.one_hot(y, K).float()) ** 2).sum(1).mean()


def run_supervised_frozen(name, seed=42, epochs=3, bs=32, head_lr=1e-3, loss="ce"):
    if done(name): return
    torch.manual_seed(seed)
    head = BanditHead(1536, 256, K).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=head_lr)
    t0, accs = time.perf_counter(), []
    for ep in range(epochs):
        for idx in torch.randperm(len(X_tr), device=dev).split(bs):
            l = sup_loss(head(X_tr[idx]), y_tr[idx], loss)
            opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad():
            accs.append((head(X_te).argmax(1) == y_te).float().mean().item())
        print(f"[{name}] epoch {ep + 1}: held-out {accs[-1]:.4f}")
    save(dict(heldout=accs, seconds=time.perf_counter() - t0,
              cfg=dict(seed=seed, epochs=epochs, bs=bs, head_lr=head_lr, loss=loss)), name)


def run_supervised_lora(name, seed=42, epochs=3, bs=32, head_lr=1e-3, lora_lr=1e-4, loss="ce"):
    if done(name): return
    head, opt, lora_params = reset_run(seed, head_lr, lora_lr)
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    t0, accs = time.perf_counter(), []
    for ep in range(epochs):
        model.train(); head.train()
        for idx in torch.randperm(len(train_texts)).split(bs):
            x = (get_lora_embeddings_batch([train_texts[i] for i in idx.tolist()]) - mu) / sd
            l = sup_loss(head(x), y_tr[idx.to(dev)], loss)
            opt.zero_grad(set_to_none=True); l.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0); opt.step()
        accs.append(heldout_acc(head))
        print(f"[{name}] epoch {ep + 1}: held-out {accs[-1]:.4f}")
    save(dict(heldout=accs, seconds=time.perf_counter() - t0,
              peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0,
              cfg=dict(seed=seed, epochs=epochs, bs=bs, head_lr=head_lr, lora_lr=lora_lr, loss=loss)), name)


# --------------------------------------------------------------------------- K = 10 control
def run_k10(seeds, n_rounds=20_000, sup_epochs=5, B=4, gamma=0.05, head_lr=1e-3):
    if done("k10_results"): return
    k = 10
    top = torch.bincount(y_tr, minlength=K).topk(k).indices
    remap = torch.full((K,), -1, dtype=torch.long, device=dev); remap[top] = torch.arange(k, device=dev)
    trm, tem = torch.isin(y_tr, top), torch.isin(y_te, top)
    Xtr, ytr, Xte, yte = X_tr[trm], remap[y_tr[trm]], X_te[tem], remap[y_te[tem]]
    print(f"K=10 subset: {len(Xtr)} train / {len(Xte)} test")

    torch.manual_seed(0)                                     # supervised ceiling
    head = BanditHead(1536, 256, k).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    for _ in range(sup_epochs):
        for idx in torch.randperm(len(Xtr), device=dev).split(64):
            l = F.cross_entropy(head(Xtr[idx]), ytr[idx])
            opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad():
        ceiling = (head(Xte).argmax(1) == yte).float().mean().item()

    finals = {}
    for seed in seeds:                                       # frozen epsilon-greedy bandit
        torch.manual_seed(seed)
        head = BanditHead(1536, 256, k).to(dev)
        opt = torch.optim.Adam(head.parameters(), lr=head_lr)
        rows = torch.arange(B, device=dev)
        rounds_done, perm, pos = 0, torch.randperm(len(Xtr), device=dev), 0
        while rounds_done < n_rounds:
            if pos + B > len(perm):
                perm, pos = torch.randperm(len(Xtr), device=dev), 0
            idx = perm[pos:pos + B]; pos += B
            scores = torch.sigmoid(head(Xtr[idx]))
            with torch.no_grad():
                probs = torch.full_like(scores, gamma / k)
                probs[rows, scores.argmax(1)] += 1 - gamma
                a = torch.multinomial(probs, 1).squeeze(1)
                r = (a == ytr[idx]).float(); p_a = probs[rows, a]
            loss = (0.5 * (scores[rows, a] - r) ** 2 / p_a).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            rounds_done += B
        with torch.no_grad():
            finals[seed] = (head(Xte).argmax(1) == yte).float().mean().item()
        print(f"[k10] seed {seed}: held-out {finals[seed]:.4f}")
    v = np.array(list(finals.values())) * 100
    print(f"[k10] bandit {v.mean():.1f} +/- {v.std():.1f}  | supervised ceiling {ceiling * 100:.1f}")
    save(dict(ceiling=ceiling, bandit=finals, n_rounds=n_rounds, seconds=0), "k10_results")


# --------------------------------------------------------------------------- main
ALL = ["frozen", "lora", "lora_warm", "linucb", "drift", "supervised", "k10"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="+", default=["all"], choices=ALL + ["all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--rounds", type=int, default=100_000)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--metatool", default="MetaTool")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--quick", action="store_true", help="smoke test (2k rounds, 1 seed)")
    args = ap.parse_args()

    exps = ALL if "all" in args.exp else args.exp
    R, seeds, sup_epochs = args.rounds, args.seeds, 3
    if args.quick:
        R, seeds, sup_epochs = 2_000, [42], 1
        args.out = args.out.rstrip("/") + "_quick"
    OUT = args.out
    os.makedirs(OUT, exist_ok=True)
    tag = "100k" if R == 100_000 else f"{R // 1000}k"
    T1 = R // 2
    warm = min(10_000, R // 10)

    setup(args)
    if "linucb" in exps or "drift" in exps:
        Z_tr, Z_te = pca_features()
    new_mask = drift_setup() if "drift" in exps else None

    for s in seeds:
        if "frozen" in exps:
            run_frozen(f"frozen_B4_{tag}_s{s}", seed=s, n_rounds=R, eval_every=R // 10)
        if "linucb" in exps:
            run_linucb(f"linucb_{tag}_s{s}", Z_tr, Z_te, seed=s, n_rounds=R, eval_every=R // 10)
        if "drift" in exps:
            run_drift(f"drift_frozen_s{s}", False, new_mask, seed=s, T1=T1, T2=R - T1, eval_every=R // 20)
            run_linucb_drift(f"drift_linucb_s{s}", Z_tr, Z_te, new_mask, seed=s, T1=T1, T2=R - T1,
                             eval_every=R // 20)
    if "supervised" in exps:
        run_supervised_frozen("sup_frozen_ce_s42", loss="ce", epochs=sup_epochs)
        run_supervised_frozen("sup_frozen_mse_s42", loss="mse", epochs=sup_epochs)
    if "k10" in exps:
        run_k10(seeds, n_rounds=20_000 if not args.quick else 2_000)

    # GPU-heavy LoRA runs last (about 30-40 min each on an A100 at 100k rounds)
    for s in seeds:
        if "lora" in exps:
            run_lora(f"lora_plain_{tag}_s{s}", seed=s, n_rounds=R, eval_every=R // 10)
        if "lora_warm" in exps:
            run_lora(f"lora_warm10k_{tag}_s{s}", seed=s, n_rounds=R, eval_every=R // 10, warmup_rounds=warm)
        if "drift" in exps:
            run_drift(f"drift_lora_s{s}", True, new_mask, seed=s, T1=T1, T2=R - T1, eval_every=R // 20)
            run_drift(f"drift_lora_warm10k_s{s}", True, new_mask, seed=s, T1=T1, T2=R - T1,
                      eval_every=R // 20, warmup_rounds=warm)
    if "supervised" in exps:
        run_supervised_lora("sup_lora_ce_lr1e-4_s42", lora_lr=1e-4, epochs=sup_epochs)
        run_supervised_lora("sup_lora_ce_lr1e-5_s42", lora_lr=1e-5, epochs=sup_epochs)
    print("all done; now run:  python make_paper_figures.py --runs", OUT)
