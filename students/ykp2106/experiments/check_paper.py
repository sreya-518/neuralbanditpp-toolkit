"""Static checks on the LaTeX paper, for use where acmart is not installed.

Checks that every \\cite key is in the .bib file, every \\ref/\\eqref/\\cref/\\Cref target has a
\\label, every \\input and \\includegraphics target exists (resolving \\graphicspath), and that no
section file is empty. Usage: python experiments/check_paper.py [paper/main.tex]; exits 1 on errors.
With --zip FILE it extracts the Overleaf zip into a temporary directory (outside the repo, so the
../figures/ fallback in \\graphicspath cannot hide a file missing from the zip) and checks main.tex there.
"""
from __future__ import annotations

import re
import sys
import tempfile
import zipfile
from pathlib import Path

GRAPHIC_EXTS = ("", ".pdf", ".png", ".jpg", ".jpeg")
CITE_RE = re.compile(r"\\(?:no)?cite[a-zA-Z]*\*?(?:\[[^\]]*\]){0,2}\{([^}]*)\}")
REF_RE = re.compile(r"\\(?:ref|eqref|pageref|autoref|cref|Cref|crefrange|Crefrange)\*?\{([^}]*)\}")
LABEL_RE = re.compile(r"\\label\{([^}]*)\}")
INPUT_RE = re.compile(r"\\(?:input|include)\{([^}]*)\}")
GRAPHICS_RE = re.compile(r"\\includegraphics\*?(?:\[[^\]]*\])?\{([^}]*)\}")
GRAPHICSPATH_RE = re.compile(r"\\graphicspath\{((?:\{[^}]*\})+)\}")
BIB_RE = re.compile(r"\\bibliography\{([^}]*)\}")
BIBKEY_RE = re.compile(r"@\w+\s*\{\s*([^,\s]+)\s*,")


def strip_comments(text: str) -> str:
    """Drop everything after an unescaped % on each line."""
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in text.splitlines())


def _keys(matches: list[str]) -> list[str]:
    return [k.strip() for m in matches for k in m.split(",") if k.strip()]


def _collect(path: Path, root: Path, files: dict[Path, str], errors: list[str]) -> None:
    """Read path and, recursively, every file it \\inputs (relative to the main file's directory)."""
    if path in files:
        return
    files[path] = strip_comments(path.read_text(encoding="utf-8"))
    for target in INPUT_RE.findall(files[path]):
        p = root / target
        if p.suffix != ".tex":
            p = p.with_name(p.name + ".tex")
        if p.exists():
            _collect(p, root, files, errors)
        else:
            errors.append(f"{path.name}: \\input target not found: {target}")


def check(main: Path) -> list[str]:
    """Return a list of human-readable problems; empty means the paper passes."""
    main = Path(main).resolve()
    root = main.parent
    errors: list[str] = []
    files: dict[Path, str] = {}
    _collect(main, root, files, errors)
    text = "\n".join(files.values())

    for p, body in files.items():
        if p != main and "sections" in p.parts and not body.strip():
            errors.append(f"{p.relative_to(root)}: section file is empty")

    bib_keys: set[str] = set()
    for bib in _keys(BIB_RE.findall(text)):
        b = root / (bib if bib.endswith(".bib") else bib + ".bib")
        if not b.exists():
            errors.append(f"bibliography file not found: {b.name}")
            continue
        bib_keys |= set(BIBKEY_RE.findall(b.read_text(encoding="utf-8")))
    for key in sorted(set(_keys(CITE_RE.findall(text))) - bib_keys):
        errors.append(f"\\cite key not in bibliography: {key}")

    labels = set(_keys(LABEL_RE.findall(text)))
    for key in sorted(set(_keys(REF_RE.findall(text))) - labels):
        errors.append(f"reference has no \\label: {key}")

    gp = GRAPHICSPATH_RE.search(text)
    dirs = [root] + ([root / d for d in re.findall(r"\{([^}]*)\}", gp.group(1))] if gp else [])
    for target in GRAPHICS_RE.findall(text):
        if not any((d / (target + ext)).is_file() for d in dirs for ext in GRAPHIC_EXTS):
            errors.append(f"\\includegraphics target not found: {target}")
    return errors


def check_zip(zip_path: Path) -> list[str]:
    """Extract an Overleaf zip to a temporary directory and check its main.tex."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "zip"
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(root)
        if not (root / "main.tex").is_file():
            return [f"{zip_path}: no main.tex at the root of the zip"]
        return check(root / "main.tex")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["--zip"] and len(args) == 2:
        errors = check_zip(Path(args[1]))
        for e in errors:
            print(f"ERROR: {e}")
        print(f"check_paper: {len(errors)} problem(s) in {args[1]}")
        return 1 if errors else 0
    path = Path(args[0]) if args else Path(__file__).resolve().parents[1] / "paper" / "main.tex"
    errors = check(path)
    for e in errors:
        print(f"ERROR: {e}")
    print(f"check_paper: {len(errors)} problem(s) in {path}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
