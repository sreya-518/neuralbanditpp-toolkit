"""Merge follow-up evidence and package locally, preserving the final-results delivery."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile
import zlib

from package_final import LIMIT, ROOT, digest, publishing, raw, repo_files, write_path

MATERIAL = ROOT / "paper_materials"
DEST = ROOT.parent / "deliverables"
STATE = ROOT.parent / "followup"
REPORT = ROOT / "reports/REPORT_stage2_second_attempt.md"
TAG = "followup-results"
FILES = ("4_followup.zip", "final_repository_v2.zip")
COST_SECTION = "\n## Isolated computational cost\n"


def git(*args):
    return subprocess.check_output(["git", *map(str, args)], cwd=ROOT)


def timing_table(numbers):
    fields = ["method", "stream", "seed", "rounds", "workers", "seconds", "ms_per_round",
              "stored_parameters", "parameter_mb", "peak_rss_mb", "rss_before_mb", "peak_increment_mb", "rss_peak_reset"]
    records = [json.loads(p.read_text()) for p in sorted((ROOT / "results/followup_costs").glob("*.json"))]
    costs = [{k: r[k] for k in fields} for r in records]
    with (MATERIAL / "stage2_second_costs.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fields)
        out.writeheader()
        out.writerows(costs)
    header = ["Method", "ms/round", "Parameters", "Peak RSS (MB)"]
    rows = [[r["method"], f"{r['ms_per_round']:.5f}", f"{r['stored_parameters']:,}", f"{r['peak_rss_mb']:.1f}"] for r in costs]
    tex = [r"\begin{tabular}{lrrr}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    tex += [" & ".join(row) + r" \\" for row in rows] + [r"\bottomrule", r"\end{tabular}"]
    (MATERIAL / "stage2_second_costs.tex").write_text("\n".join(tex) + "\n")
    summary = ["| " + " | ".join(header) + " |", "|---|---:|---:|---:|"]
    summary += ["| " + " | ".join(row) + " |" for row in rows]
    REPORT.write_text(REPORT.read_text().split(COST_SECTION)[0].rstrip() + "\n" + COST_SECTION +
        "\nCovertype C0, seed 10, 200,000 rounds, one worker per design. Each simulation starts after kernel warm-up and runs in its own process after the experiment queue closes. Peak RSS includes the dataset and runtime. The 200,000-round timing runs supply costs only.\n\n" +
        "\n".join(summary) + "\n\n[Full timing measurements](../paper_materials/stage2_second_costs.csv) · [Booktabs table](../paper_materials/stage2_second_costs.tex)\n")
    numbers["costs"] = costs


def apply_addendum(path, section):
    original = git("show", "final-results:" + str(path.relative_to(ROOT))).decode()
    if not path.read_text().startswith(original.rstrip()):
        raise RuntimeError(f"Unexpected historical changes in {path}")
    path.write_text(original.rstrip() + "\n\n" + section.rstrip() + "\n")


def materials():
    datasets = json.loads((MATERIAL / "datasets_numbers.json").read_text())
    memory = json.loads((MATERIAL / "stage2_second_numbers.json").read_text())
    timing_table(memory)
    datasets["sources"] = json.loads((ROOT / "logs/followup/openml_sources.json").read_text())
    base_path = MATERIAL / "key_numbers.json"
    base = git("show", "final-results:paper_materials/key_numbers.json").decode()
    old = json.loads(base)
    working = json.loads(base_path.read_text())
    for k in ("datasets", "stage2_second"):
        working.pop(k, None)
    if working != old:
        raise ValueError("Historical key numbers changed")
    # Preserve the original JSON body and its number formatting byte-for-byte.
    new = json.dumps({"datasets": datasets, "stage2_second": memory}, indent=2, allow_nan=False)
    merged = base.rstrip()[:-1].rstrip() + ",\n" + new.split("\n", 1)[1] + "\n"
    assert json.loads(merged) == dict(old, datasets=datasets, stage2_second=memory)
    base_path.write_text(merged)
    figs = {"datasets_regret": "Cumulative mistakes on Letter and Pendigits, stationary and rotating",
            **memory["figures"]}
    entries = ["## Follow-up experiments", "", "| Figure | Content | Files |", "|---|---|---|"]
    for stem, description in figs.items():
        links = []
        for ext in ("pdf", "png", "csv"):
            if not (MATERIAL / f"{stem}.{ext}").is_file():
                raise ValueError(f"Missing {stem}.{ext}")
            links.append(f"[{ext.upper()}]({stem}.{ext})")
        entries.append("| " + " | ".join((stem, description, " · ".join(links))) + " |")
    apply_addendum(MATERIAL / "figure_index.md", "\n".join(entries))
    text = ["## Follow-up results", "",
        "Letter and Pendigits use a perfect-classifier reference. The hypothesis requires a paired 95% interval favoring TC against each of nine comparators. The per-arm variant is reported separately.", "",
        "| Dataset | Stream | TC mean regret | TC last-100k accuracy | Comparisons supporting TC | Hypothesis |",
        "|---|---|---:|---:|---:|---|"]
    for h in datasets["hypotheses"]:
        row = next(r for r in datasets["endpoints"] if r["dataset"] == h["dataset"] and r["stream"] == h["stream"] and r["method"] == "TC")
        avg = "—" if row["regret_mean"] is None else f"{row['regret_mean']:,.0f}"
        acc = "—" if row["accuracy_pct_mean"] is None else f"{row['accuracy_pct_mean']:.2f}%"
        text.append(f"| {h['dataset'].title()} | {h['stream']} | {avg} | {acc} | {h['passed']}/{h['planned']} | {h['verdict']} |")
    variant_pairs = [r for r in datasets["paired"] if r["method"] == "F7 per arm" and r["n"] == 10]
    if variant_pairs:
        better = sum(r["hi95"] < 0 for r in variant_pairs)
        text += ["", f"The per-arm variant reduced mean regret with a paired 95% interval below zero in {better}/{len(variant_pairs)} complete comparisons with TC."]
    heldout = {(r["hypothesis"], r["stream"]): r for r in memory["hypotheses"] if r["n"] == 10}
    estimates = []
    for h, streams in (("H1", ("C2", "C3")), ("H2", ("C0", "C1"))):
        if all((h, stream) in heldout and heldout[h, stream]["ratio"] is not None for stream in streams):
            first, second = (heldout[h, stream]["ratio"] for stream in streams)
            if h == "H1":
                estimates.append(f"The frozen policy closed {first:.1%} of the TC-to-oracle regret gap on C2 returns and {second:.1%} on C3 returns.")
            else:
                estimates.append(f"Its total regret was {first:.4f} times TC’s on C0 and {second:.4f} on C1.")
    verdict = memory["gate_status"]
    gate_text = ("passed with " + memory["first_pass"]["variant"] if verdict == "pass" else "failed" if verdict == "fail" else "was incomplete")
    text += ["", f"The second SnapBack gate {gate_text} on development seeds 0–2. Held-out results were " +
             ", ".join(h + " " + value for h, value in memory["outcomes"].items()) + ".",
             *estimates, "", "[Dataset report](reports/REPORT_datasets.md) · [Second memory report](reports/REPORT_stage2_second_attempt.md) · [Figure index](paper_materials/figure_index.md)",
             "", "Run the following from the repository with the locked Python dependencies. Both OpenML caches are included. To rebuild the dataset study, run the two crash checks first, then the two full experiments. Extract the historical raw_results.zip alongside final_repository_v2.zip to supply the original Covertype reference trajectories. The v2 archive contains all follow-up checkpoints. With these archives extracted, the report commands below can run directly. The experiment commands also support rebuilding the simulations in a fresh results directory containing the historical references.", "",
             "```bash", "export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1",
             "export PYTHONPATH=src", "for ds in letter pendigits; do python scripts/run_experiment.py followup_${ds}_check --workers 11; done",
             "for ds in letter pendigits; do python scripts/run_experiment.py followup_${ds} --workers 11; done",
             "python scripts/report_datasets.py",
             "python scripts/run_experiment.py stage2_second_diagnose --workers 3", "python scripts/diagnose_second.py",
             *[f"python scripts/run_experiment.py stage2_second_gate_{i+1} --workers 6" for i in range(len(memory["gate"]))],
             *(["python scripts/run_experiment.py stage2_second_confirm --workers 11"] if verdict == "pass" else []),
             "python scripts/report_stage2_second.py", "python scripts/benchmark_second.py",
             "python scripts/package_followup.py materials", "python scripts/verify_followup.py", "```"]
    apply_addendum(ROOT / "README.md", "\n".join(text))


def create_archives():
    head = git("rev-parse", "HEAD").decode().strip()
    if git("rev-parse", TAG+"^{commit}").decode().strip() != head or git("status", "--porcelain"):
        raise ValueError("Packaging requires a clean, tagged repository")
    changes = [Path(p) for p in git("diff", "--name-only", "--diff-filter=AM", "final-results", TAG).decode().splitlines()]
    selected = [p for p in changes if p.parts[0] in ("reports", "paper_materials", "logs", "docs", "configs") or p == Path("README.md")]
    with publishing(DEST / FILES[0]) as z:
        for p in selected:
            z.write(ROOT / p, p)
    # The v1 raw companion already contains the old trajectories. Verify each
    # old local array against its archived member before omitting the duplicate.
    with ZipFile(DEST / "raw_results.zip") as old, publishing(DEST / FILES[1]) as z:
        old_raw = {i.filename: i for i in old.infolist()}
        excluded = set()
        for path in repo_files():
            name = str(Path(ROOT.name) / path.relative_to(ROOT))
            if raw(path) and name in old_raw:
                info = old_raw[name]
                if info.file_size != path.stat().st_size:
                    raise ValueError(f"Historical raw file changed: {path}")
                crc = 0
                with path.open("rb") as f:
                    while chunk := f.read(1024*1024):
                        crc = zlib.crc32(chunk, crc)
                if crc != info.CRC:
                    raise ValueError(f"Historical raw file changed: {path}")
                excluded.add(name)
                continue
            write_path(z, path, name)
        if excluded != set(old_raw):
            raise ValueError("One or more historical raw files are missing locally")
    if (DEST / FILES[1]).stat().st_size >= LIMIT:
        raise ValueError("Repository v2 exceeded E6 size limit; split new raw arrays before publishing the manifest")
    desc = ["Follow-up reports, tables, figures, preregistrations and execution logs",
            "Tagged repository, Git history and all new raw results. Extract the existing raw_results.zip alongside it for historical raw arrays."]
    rows = [f"Follow-up delivery ({TAG} {head})", ""]
    for name, note in zip(FILES, desc):
        file = DEST / name
        rows += [f"{name}  ({file.stat().st_size:,} bytes)", "  " + note, "  SHA-256 " + digest(file), ""]
    readme = DEST / "README.txt"
    prefix = readme.read_bytes().split(b"\nFollow-up delivery (")[0]
    readme.write_bytes(prefix.rstrip(b"\n") + b"\n\n" + ("\n".join(rows)+"\n").encode())


def marker():
    numbers = json.loads((MATERIAL / "key_numbers.json").read_text())
    start = re.search(r"^T0 UTC (\S+)", (STATE / "PROGRESS.md").read_text(), re.M).group(1)
    rows = [f"Start UTC {start}", f"End UTC {datetime.now(timezone.utc).isoformat(timespec='seconds')}"]
    for h in numbers["datasets"]["hypotheses"]:
        rows.append(f"{h['dataset'].title()}, {h['stream']}: {h['verdict']}, {h['passed']}/{h['planned']} paired intervals favor TC.")
    s = numbers["stage2_second"]
    gate = s["first_pass"]["variant"] if s["first_pass"] else f"{len(s['gate'])} candidates tested"
    rows.append(f"SnapBack second G1: {s['gate_status']} ({gate}); held-out " +
                ", ".join(f"{h} {s['outcomes'][h]}" for h in ("H1", "H2", "H3", "H4")) + ".")
    manifest = (DEST / "README.txt").read_text()
    for name in FILES:
        checksum = digest(DEST / name)
        if not re.search(rf"^{re.escape(name)}  \([^\n]+\)\n[^\n]+\n  SHA-256 {checksum}$", manifest, re.M):
            raise ValueError(f"Archive integrity verification failed for {name}")
    rows.extend(["", *[str(DEST / fn) for fn in FILES]])
    path = STATE.parent / "FOLLOWUP_DONE"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(rows)+"\n")
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phases = {"materials": materials, "archives": create_archives, "marker": marker}
    parser.add_argument("phase", choices=phases)
    phases[parser.parse_args().phase]()
