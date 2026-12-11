"""Build Step E materials, archives or completion marker as separately restartable phases."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import io
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import zipfile

import final_materials as F

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = 1024 * 1024
LIMIT = 500_000_000
BUNDLES = {"1_reproduction.zip": "Figure 1 reproduction, historical readings and tabular evidence",
           "2_stage1.zip": "Tracking committee, comparator and ablation evidence",
           "3_stage2.zip": "Recurrent streams, development gate and confirmation evidence",
           "final_repository.zip": "Repository with git history, code, UCI source data, reports and paper materials",
           "raw_results.zip": "Raw numerical results separated to keep the repository archive under 500 MB",
           "trials_archive.zip": "Historical project tree, including its old repository and a data-stripped copy of the original code bundle"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNKS), b""):
            h.update(block)
    return h.hexdigest()


def verify(path):
    with zipfile.ZipFile(path) as z:
        if not z.namelist() or len(set(z.namelist())) != len(z.namelist()):
            raise ValueError(f"Empty archive or duplicate names at {path}")
        invalid = z.testzip()
        if invalid is not None:
            raise ValueError(f"CRC mismatch in {path}: {invalid}")


@contextmanager
def publishing(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_suffix(".partial")
    with zipfile.ZipFile(draft, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as target:
        yield target
    verify(draft)
    draft.replace(path)


def group_archives(dest, numbers):
    material = ROOT / "paper_materials"
    reports = ROOT / "reports"
    stage2 = reports / ("REPORT_stage2_negative.md" if (ROOT / "configs/stage2_negative.json").exists()
                        else "REPORT_stage2.md")
    shared = [material / "costs.csv", material / "costs.tex",
              *sorted(material.glob("execution_status.*")),
              *sorted((ROOT / "configs").glob("overnight_cuts.json"))]
    audit = ROOT / "docs/execution"
    shared.extend(audit / name for name in ("DECISIONS.md", "PROGRESS.md", "queue.log", "jobs.tsv"))
    groups = {
        "1_reproduction.zip": [reports / "REPORT_reproduction_final.md", ROOT / "docs/reproduction_search.md",
                               ROOT / "configs/figure1_digitized.json",
                               *sorted((ROOT / "configs").glob("frozen_*")),
                               *sorted((ROOT / "docs/search_sources").rglob("*")),
                               *sorted(material.glob("reproduction_*")), *sorted(material.glob("figure_R1.*"))],
        "2_stage1.zip": [reports / "REPORT_stage1.md", *sorted(material.glob("stage1_*")),
                         *sorted((ROOT / "configs").glob("stage1_*.json"))],
        "3_stage2.zip": [stage2, *sorted(material.glob("stage2_*")),
                         *sorted((ROOT / "configs").glob("stage2_*.json")),
                         *sorted((ROOT / "docs").glob("PREREGISTRATION_stage2.md")),
                         *sorted((ROOT / "logs").glob("*.csv"))],
    }
    for name in numbers["stage1"]["figures"]:
        groups["2_stage1.zip"].extend(material.glob(name + ".*"))
    for filename, paths in groups.items():
        with publishing(dest / filename) as archive:
            for path in sorted(set(paths + shared)):
                if path.is_file():
                    archive.write(path, path.relative_to(ROOT))


def tree(root, exclude):
    """Enumerate links themselves; never follow their potentially external contents."""
    for directory, dirs, files in os.walk(root, followlinks=False):
        base = Path(directory)
        dirs.sort()
        retained = []
        for name in dirs:
            path = base / name
            if exclude(path, True):
                continue
            if path.is_symlink():
                yield path
            else:
                retained.append(name)
        dirs[:] = retained
        for name in sorted(files):
            path = base / name
            if not exclude(path, False):
                yield path


def write_path(archive, path, name):
    if path.is_symlink():
        entry = zipfile.ZipInfo(str(name))
        entry.create_system = 3
        entry.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(entry, os.readlink(path))
    else:
        archive.write(path, name)


def repo_files():
    def exclude(path, directory):
        if directory:
            return path.name in ("__pycache__", ".pytest_cache", ".mypy_cache", ".venv", "conda-meta") or (path / "pyvenv.cfg").exists()
        return path.suffix in (".pyc", ".nbi", ".nbc", ".partial", ".tmp", ".lock") or path.name == "COMMIT_EDITMSG"
    return list(tree(ROOT, exclude))


def raw(path):
    relative = path.relative_to(ROOT)
    return relative.parts[0] == "results" and path.suffix in (".npz", ".npy")


def repository_zip(dest):
    files = repo_files()
    path = dest / "final_repository.zip"
    def save(target, selected):
        with publishing(target) as archive:
            for p in selected:
                write_path(archive, p, Path(ROOT.name) / p.relative_to(ROOT))
    # Use the compressed size, including central directory and history, for the split.
    save(path, files)
    split = path.stat().st_size >= LIMIT
    if split:
        save(dest / "raw_results.zip", (p for p in files if raw(p)))
        save(path, (p for p in files if not raw(p)))
        if path.stat().st_size >= LIMIT:
            raise ValueError("The repository exceeds 500 MB even after moving all raw result arrays.")
    return split


def excluded_trial_path(parts):
    return any(p.lower() in ("data", ".venv", "venv", "conda-meta", "__pypackages__") for p in parts)


def trials_zip(source, dest):
    if not (source / "INDEX.md").is_file():
        raise ValueError(f"Missing inventory in {source}")
    def exclude(path, directory):
        if excluded_trial_path(path.relative_to(source).parts):
            return True
        return directory and ((path / "pyvenv.cfg").is_file() or (path / "conda-meta").is_dir())
    with publishing(dest / "trials_archive.zip") as archive:
        for path in tree(source, exclude):
            name = Path("trials") / path.relative_to(source)
            if path.suffix == ".zip" and not path.is_symlink():
                # Preserve every non-data member of the historical distribution.
                memory = io.BytesIO()
                with zipfile.ZipFile(path) as original, zipfile.ZipFile(memory, "w") as stripped:
                    for member in original.infolist():
                        if not excluded_trial_path(PurePosixPath(member.filename).parts):
                            stripped.writestr(member, original.read(member))
                archive.writestr(str(name), memory.getvalue())
            else:
                write_path(archive, path, name)


def tagged_head():
    def rev(ref):
        return subprocess.check_output(["git", "rev-parse", "--verify", ref], cwd=ROOT, text=True).strip()
    head = rev("HEAD")
    if rev("final-results^{commit}") != head:
        raise ValueError("The local final-results tag must point to the packaged HEAD.")
    return head


def archive_manifest(dest, split, revision):
    names = [n for n in BUNDLES if n != "raw_results.zip" or split]
    records = []
    for name in names:
        p = dest / name
        verify(p)
        records += [f"{name}  ({p.stat().st_size:,} bytes)", "  " + BUNDLES[name],
                    "  SHA-256 " + digest(p), ""]
    body = ["Neural committee bandits — delivery", f"Local final-results commit {revision}", "",
            "Extract final_repository.zip into the desired destination. " +
            ("Extract raw_results.zip into that same destination." if split else "Raw result arrays are included in the repository archive."),
            "Open neural-committee-bandits/README.md to reproduce the reports. Trials include prior results and source. "
            "Historical dataset and environment copies are omitted from trials; the original UCI data are in the final repository.", "",
            *records, "README.txt  This inventory and archive integrity information."]
    F.write_text(dest / "README.txt", "\n".join(body))
    return names


def marker(state, dest, output):
    revision = tagged_head()
    inventory = (dest / "README.txt").read_text()
    if f"Local final-results commit {revision}" not in inventory:
        raise ValueError("Archive inventory must identify the final-results revision.")
    names = [name for name in BUNDLES if re.search(rf"^{re.escape(name)}\s+\(", inventory, re.M)]
    if set(BUNDLES) - set(names) - {"raw_results.zip"}:
        raise ValueError("The delivery inventory is missing one or more required archives.")
    for name in names:
        path = dest / name
        if not re.search(rf"^{re.escape(name)}\s+\([^\n]+\)\n[^\n]*\n\s+SHA-256 {digest(path)}$", inventory, re.M):
            raise ValueError(f"Archive changed since verification: {name}")
    progress = (state / "PROGRESS.md").read_text()
    t0 = re.search(r"^T0\s+(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)", progress, re.M)
    if not t0:
        raise ValueError(f"Missing UTC start in {state}/PROGRESS.md")
    end = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    data = F.read_json(ROOT / "paper_materials/key_numbers.json")
    if len(data["headlines"]) != 5:
        raise ValueError("Expected five recorded result statements.")
    if output.is_file():
        # A completed marker belongs to the specific run and delivery.
        old = output.read_text()
        if f"T0 {t0.group(1)}" not in old or any(str(dest / n) not in old for n in names):
            raise ValueError(f"Existing completion marker differs at {output}")
        return
    lines = [f"T0 {t0.group(1)}", f"End {end}", *[" ".join(s.split()) for s in data["headlines"]],
             "", *[str(dest / n) for n in names]]
    F.write_text(output, "\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["materials", "archives", "marker"])
    p.add_argument("--dest", type=Path, default=ROOT.parent / "deliverables")
    p.add_argument("--state", type=Path, default=Path(os.environ.get("OVERNIGHT_STATE", Path.home() / "overnight")))
    p.add_argument("--trials", type=Path, default=ROOT.parent / "trials")
    p.add_argument("--marker", type=Path, default=Path.home() / "OVERNIGHT_DONE")
    args = p.parse_args()
    dest = args.dest.resolve()
    if args.phase == "materials":
        state = args.state if args.state.is_dir() else ROOT / "docs/execution"
        data = F.build(state)
        group_archives(dest, data)
        print(f"Rebuilt paper index, key numbers, reports, README and three study archives at {dest}.")
    elif args.phase == "archives":
        revision = tagged_head()
        split = repository_zip(dest)
        trials_zip(args.trials, dest)
        names = archive_manifest(dest, split, revision)
        print(f"Verified {len(names)} archives at {dest}.")
    else:
        marker(args.state, dest, args.marker)
        print(f"Verified completion marker at {args.marker}.")


if __name__ == "__main__":
    main()
