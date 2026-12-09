"""Compile the stream engine and run every (method, condition, seed) of a protocol.

    python study/run.py study/forest/protocol.json [--workers 2] [--only NAME ...]

Per-run window logs are written to <protocol dir>/runs/ as gzip CSV and are
skipped when present, so an interrupted sweep can be resumed.
"""
import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "engine"))


def committee(grid):
    return ",".join(f"{width}:{rate:g}" for width in grid["widths"] for rate in grid["rates"])


def build(work):
    binary = work / "bandit"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", str(HERE / "engine" / "bandit.cpp"),
                    "-o", str(binary)], check=True)
    return binary, subprocess.check_output([str(binary), "--self-test"], text=True)


def make_streams(names, work):
    import streams
    if "forest" in names:
        streams.forest_stream(work / "forest.bin")
    if any(name.startswith("routing") for name in names):
        subprocess.run([sys.executable, str(HERE / "routing" / "make_stream.py"), "--out", str(work)],
                       check=True, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    runs = args.protocol.resolve().parent / "runs"
    runs.mkdir(exist_ok=True)
    grid = committee(protocol["committee"])
    jobs = []
    for name, method in protocol["methods"].items():
        if args.only and name not in args.only:
            continue
        for condition, setting in protocol["conditions"].items():
            for seed in protocol["seeds"][method["seeds"]]:
                target = runs / f"{name}__{condition}__s{seed}.csv.gz"
                if not target.exists():
                    jobs.append((target, setting, seed, method["args"].replace("GRID", grid)))
    print(f"{len(jobs)} runs to do", flush=True)
    if not jobs:
        return
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        binary, checks = build(work)
        (runs.parent / "checks.txt").write_text(checks)
        make_streams({setting["stream"] for _, setting, _, _ in jobs}, work)

        def run(job):
            target, setting, seed, method_args = job
            command = [str(binary), f"data={work / (setting['stream'] + '.bin')}", f"seed={seed}",
                       f"shift={setting['shift']}", f"rounds={protocol['rounds']}",
                       f"interval={protocol['interval']}", f"window={protocol['window']}",
                       *protocol["common_args"].split(), *method_args.split()]
            output = subprocess.check_output(command)
            partial = target.with_suffix(".part")
            with gzip.GzipFile(partial, "wb", mtime=0) as file:
                file.write(output)
            partial.rename(target)
            return target.name

        with ThreadPoolExecutor(args.workers) as pool:
            for done, name in enumerate(pool.map(run, jobs), 1):
                print(done, name, flush=True)


if __name__ == "__main__":
    main()
