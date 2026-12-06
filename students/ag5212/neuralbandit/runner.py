"""Run (agent, seed) jobs in parallel and save per-step rewards.

Each run saves results/<folder>/<file>_seed<k>.npy: a uint8 array of 0/1 rewards,
one per step. Re-running skips files that already exist. Files are written to a
temporary name and renamed, so a killed worker never leaves a truncated file.

Agents are built inside the worker process: ensemble agents must not be pickled,
because pickling breaks the link between the members' weights and the scorer's
stacked arrays (see committee.py).
"""
import os
import time
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .bandit import run
from .agents import make_agent

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'

N_STEPS = 2_500_000          # horizon of every main run
DRIFT_PERIOD = 500_000       # labels rotate every 500k steps under drift
SEEDS = list(range(10))      # evaluation seeds
TUNING_SEED = 100            # held-out seed for all extension tuning and ablations
REF = 0.93                   # regret reference: regret_t = 0.93 - r_t


def load_data():
    x_path, y_path = DATA / 'X.npy', DATA / 'y.npy'
    if not x_path.exists():
        raise SystemExit('data/X.npy not found: run  python prepare_data.py  first')
    return np.load(x_path), np.load(y_path)


def save_atomic(path, array):
    """Write to a temporary file in the same folder, then rename it onto path."""
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    with open(tmp, 'wb') as f:
        np.save(f, array)
    os.replace(tmp, path)


def one_run(name, seed, out, n_steps=N_STEPS, drift=False, file_name=None):
    """Run one agent on one seed; returns a short status tuple."""
    out = Path(out)
    path = out / f'{file_name or name}_seed{seed}.npy'
    if path.exists():
        return name, seed, out.name, 'already done'
    X, y = load_data()
    t0 = time.time()
    agent = make_agent(name, seed)
    rewards = run(agent, X, y, n_steps, seed=seed, drift_every=DRIFT_PERIOD if drift else None)
    save_atomic(path, rewards.astype(np.uint8))
    regret = float((REF - rewards).sum())
    return (name, seed, out.name, f'last-100k acc {rewards[-100_000:].mean():.4f}',
            f'regret {regret:,.0f}', f'{(time.time() - t0) / 60:.1f} min')


def run_jobs(jobs, workers=4):
    """jobs: list of dicts with the arguments of one_run. Slowest jobs should come first."""
    for j in jobs:
        Path(j['out']).mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs
            if not (Path(j['out']) / f"{j.get('file_name') or j['name']}_seed{j['seed']}.npy").exists()]
    print(f'{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run, {workers} workers',
          flush=True)
    if not todo:
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one_run, **j) for j in todo]
        for f in as_completed(futures):
            print(*f.result(), sep=' | ', flush=True)


def base_parser(description):
    ap = argparse.ArgumentParser(description=description,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=4, help='parallel processes (default 4)')
    ap.add_argument('--seeds', type=int, nargs='+', default=SEEDS, help='evaluation seeds (default 0-9)')
    ap.add_argument('--dry-run', action='store_true', help='list the jobs without running them')
    return ap


def dispatch(jobs, args):
    if args.dry_run:
        for j in jobs:
            path = Path(j['out']) / f"{j.get('file_name') or j['name']}_seed{j['seed']}.npy"
            status = 'done' if path.exists() else 'todo'
            print(f"{status}  {j['name']:24s} seed {j['seed']:<3d} {j.get('n_steps', N_STEPS):>9,} steps "
                  f"{'drift' if j.get('drift') else 'stationary':10s} -> {path.relative_to(ROOT)}")
        return
    run_jobs(jobs, args.workers)
