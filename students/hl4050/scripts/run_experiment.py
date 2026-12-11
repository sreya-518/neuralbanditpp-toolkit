"""Run one named experiment and store its logs under ``results/``.

Examples
--------
    python scripts/run_experiment.py repro_stationary
    python scripts/run_experiment.py repro_drift --workers 8
    python scripts/run_experiment.py repro_stationary --quick       # 2 seeds, one tenth of the horizon
    python scripts/run_experiment.py repro_stationary --scale 0.01 --seeds 10   # smoke test
    python scripts/run_experiment.py --list
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ncb import experiments as E  # noqa: E402
from ncb.data import load_dataset  # noqa: E402
from ncb.checkpoints import run_checkpointed
from ncb.runner import save_experiment  # noqa: E402


def parse_seeds(text):
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return tuple(out)


def lower_priority():
    """Run at the lowest scheduling priority so that an interactive machine stays responsive."""
    try:
        if os.name == "nt":
            import ctypes

            IDLE_PRIORITY_CLASS = 0x00000040
            kernel32 = ctypes.windll.kernel32
            # Without these types the 64-bit process handle is truncated and the call fails silently.
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
            if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), IDLE_PRIORITY_CLASS):
                raise ctypes.WinError()
        else:
            os.nice(10)
    except Exception as exc:  # pragma: no cover
        print(f"could not lower the priority: {exc}")


def scale_spec(spec, factor):
    """Shrink a run in time (horizon, drift period, logging interval, member reset period)."""
    spec.horizon = max(1000, int(spec.horizon * factor))
    spec.drift_period = int(spec.drift_period * factor)
    spec.log_every = max(100, int(spec.log_every * factor))
    spec.horizon -= spec.horizon % spec.log_every
    if "reset_period" in spec.params:
        rp = spec.params["reset_period"]
        scaled = [int(v * factor) for v in rp] if isinstance(rp, (list, tuple)) else int(rp * factor)
        spec.params = dict(spec.params, reset_period=scaled)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", help="experiment name (see --list)")
    ap.add_argument("--list", action="store_true", help="list experiment names and exit")
    ap.add_argument("--seeds", type=parse_seeds, default=None, help='e.g. "10-19" or "0,1,2" (default: held-out seeds)')
    ap.add_argument("--workers", type=int, default=6, help="parallel threads (default 6)")
    ap.add_argument("--quick", action="store_true", help="2 seeds and one tenth of the horizon")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply horizon and drift period (smoke tests)")
    ap.add_argument("--priority", choices=("low", "normal"), default="low",
                    help="process priority; 'low' keeps an interactive machine responsive (default)")
    ap.add_argument("--suffix", default="", help="appended to the result file name")
    args = ap.parse_args()

    if args.list or not args.name:
        print("\n".join(sorted(E.EXPERIMENTS)))
        return
    if args.priority == "low":
        lower_priority()
    kwargs = {}
    if args.seeds is not None:
        kwargs["seeds"] = args.seeds
    elif args.quick:
        kwargs["seeds"] = (10, 11)
    dataset, specs = E.EXPERIMENTS[args.name](**kwargs)
    factor = args.scale * (0.1 if args.quick else 1.0)
    if factor != 1.0:
        for s in specs:
            scale_spec(s, factor)
    ds = load_dataset(dataset)
    print(f"experiment {args.name}: {len(specs)} runs on {ds.name} (n={ds.n}, d={ds.n_features}, K={ds.n_arms}), "
          f"{args.workers} workers", flush=True)
    name = args.name + ("_quick" if args.quick else "") + (f"_scale{args.scale:g}" if args.scale != 1.0 else "") + args.suffix
    t0 = time.perf_counter()
    results = run_checkpointed(name, ds, specs, args.workers)
    wall = time.perf_counter() - t0
    path = save_experiment(name, ds, specs, results, extra=dict(wall_seconds=wall, workers=args.workers,
                                                               scale=factor, argv=sys.argv[1:]))
    print(f"saved {path} ({wall:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
