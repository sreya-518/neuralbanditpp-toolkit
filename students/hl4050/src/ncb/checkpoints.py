"""Save each seed atomically. Queue jobs also share a machine-wide worker budget."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import queue
import threading
import time

import numpy as np

from .runner import RESULTS_DIR, run_one


def acquire_slot(control):
    import fcntl  # Only the POSIX overnight queue needs advisory locking.

    for index in range(11):
        descriptor = (control / f"slot-{index}").open("a")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return descriptor
        except BlockingIOError:
            descriptor.close()
    return None


def share_workers(name, work, one, control):
    """A slot lock is held for each real worker, including during quota changes."""
    done = queue.Queue()
    running = {}
    position = 0
    request = control / f"{name}.remaining"
    limit = control / f"{name}.limit"

    def worker(index, spec):
        try:
            done.put((index, one(spec), None))
        except BaseException as exc:
            done.put((index, None, exc))

    try:
        while position < len(work) or running:
            remaining = len(work) - position + len(running)
            tmp = request.with_suffix(".remaining.tmp")
            tmp.write_text(str(remaining))
            tmp.replace(request)
            allowed = int(limit.read_text()) if limit.exists() else 1
            while position < len(work) and len(running) < allowed:
                slot = acquire_slot(control)
                if slot is None:
                    break
                idx, spec = work[position]
                thread = threading.Thread(target=worker, args=(idx, spec))
                running[idx] = thread, slot
                thread.start()
                position += 1
            try:
                idx, value, error = done.get(timeout=1)
            except queue.Empty:
                continue
            thread, slot = running.pop(idx)
            thread.join()
            slot.close()
            if error is not None:
                raise error
            yield idx, value
    finally:
        for thread, slot in running.values():
            thread.join()
            slot.close()


def run_checkpointed(name, ds, specs, workers):
    base = RESULTS_DIR / "checkpoints" / name

    def path_for(spec):
        return base / spec.label / f"{spec.seed}.npz"

    def one(spec):
        path = path_for(spec)
        result = run_one(ds, spec)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **result)
        tmp.replace(path)
        return result

    results = [None] * len(specs)
    work = []
    for index, spec in enumerate(specs):
        path = path_for(spec)
        if path.exists():
            with np.load(path) as z:
                results[index] = dict(z)
        else:
            work.append((index, spec))
    cached = len(specs) - len(work)
    print(f"Reused {cached} stored trajectories; {len(work)} to compute.", flush=True)
    start = time.monotonic()

    def store(count, index, value):
        results[index] = value
        spec = specs[index]
        print(f"[{count}/{len(specs)}] {spec.label} seed {spec.seed} ({time.monotonic()-start:.0f}s elapsed)", flush=True)

    if os.environ.get("NCB_QUEUE_CONTROL"):
        shared = Path(os.environ["NCB_QUEUE_CONTROL"])
        for count, (index, value) in enumerate(share_workers(name, work, one, shared), cached+1):
            store(count, index, value)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = {pool.submit(one, spec): index for index, spec in work}
            for count, future in enumerate(as_completed(tasks), cached+1):
                store(count, tasks[future], future.result())
    return results
