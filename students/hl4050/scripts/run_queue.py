"""Run at most two named experiments, sharing eleven worker slots between them."""
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = Path(os.environ.get("OVERNIGHT_STATE", Path.home() / "overnight"))
BUDGET = 11
ENV = os.environ.copy()
ENV.update({key: "1" for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")})
ENV["PYTHONPATH"] = str(ROOT / "src")
CONTROL = STATE / "worker-slots"
ENV["NCB_QUEUE_CONTROL"] = str(CONTROL)


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append(path, message):
    with (STATE / path).open("a") as f:
        print(message, file=f, flush=True)


def set_limit(name, value):
    path = CONTROL / f"{name}.limit"
    if path.exists() and path.read_text() == str(value):
        return
    tmp = path.with_suffix(".limit.tmp")
    tmp.write_text(str(value))
    tmp.replace(path)


def redispatch(active):
    wants = {}
    limits = {}
    for name, (_, priority, _) in active.items():
        request = CONTROL / f"{name}.remaining"
        wants[name] = min(BUDGET, int(request.read_text())) if request.exists() else priority
        limits[name] = min(priority, wants[name])
    # Priority counts give each experiment a nominal share. Lend spare slots
    # whenever the other experiment drains its last seeds or no job is waiting.
    if sum(limits.values()) > BUDGET:
        first, second = limits
        limits[first] = max(1, min(limits[first], BUDGET - max(1, min(limits[second], BUDGET//2))))
        limits[second] = min(limits[second], BUDGET-limits[first])
    for name in active:
        limits[name] += min(wants[name] - limits[name], BUDGET - sum(limits.values()))
    for name, value in limits.items():
        set_limit(name, value)


def main():
    CONTROL.mkdir(parents=True, exist_ok=True)
    lock = (STATE / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    active = {}
    failed = set()
    try:
        while not (STATE / "queue.stop").exists():
            for name, (proc, _, log) in list(active.items()):
                rc = proc.poll()
                if rc is not None:
                    append("queue.log", f"{utc()} end {name} exit={rc}")
                    log.close()
                    if rc:
                        failed.add(name)
                    del active[name]
            for line in (STATE / "queue.txt").read_text().splitlines():
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                name, value = line.split()
                preferred = int(value)
                assert 0 < preferred <= BUDGET
                if name in active or name in failed:
                    continue
                if all((ROOT/"results"/(name+ext)).is_file() for ext in (".json",".npz")):
                    continue
                if len(active) == 2:
                    break
                set_limit(name, 1)
                cmd = [sys.executable, "-u", "scripts/run_experiment.py", name, "--workers", str(BUDGET)]
                path = STATE/"logs"/(name+".log")
                log = path.open("a")
                # Children inherit the queue lock. If the dispatcher dies, a
                # replacement cannot repeat a surviving child's unfinished seed.
                proc = subprocess.Popen(cmd, env=ENV, cwd=ROOT, stdout=log,
                                        stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
                active[name] = proc, preferred, log
                append("queue.log", f"{utc()} start {name} share={preferred} pid={proc.pid}")
                append("jobs.tsv", "\t".join((name,str(proc.pid),utc(),shlex.join(cmd),str(path),f"results/{name}.npz")))
            redispatch(active)
            time.sleep(2)
    finally:
        for name,(proc,_,log) in active.items():
            proc.terminate()
            rc = proc.wait()
            append("queue.log", f"{utc()} stop {name} exit={rc}; incomplete seeds have no checkpoints")
            log.close()


if __name__ == "__main__":
    main()
