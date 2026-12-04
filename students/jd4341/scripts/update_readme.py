"""Copy the generated Markdown tables and numbers into README.md.

    python scripts/update_readme.py

Each table sits between the markers <!-- table:<name> --> and <!-- /table -->, and is replaced by
paper/tables/<name>.md; each number sits between <!-- num:<Name> --> and <!-- /num --> on one line, and is replaced
by the value of \\num<Name> in paper/tables/numbers.tex. So the README always shows what was written from results/.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
TABLES = ROOT / "paper" / "tables"
BLOCK = re.compile(r"(<!-- table:([\w-]+) -->\n).*?(<!-- /table -->)", re.S)
INLINE = re.compile(r"(<!-- num:(\w+) -->).*?(<!-- /num -->)")
MACRO = re.compile(r"\\newcommand\{\\num(\w+)\}\{(.*)\}")


def table(name):
    path = TABLES / f"{name}.md"
    if not path.exists():
        sys.exit(f"README.md asks for {path.relative_to(ROOT)}, which has not been generated")
    return path.read_text()


def number(name):
    value = dict(MACRO.findall((TABLES / "numbers.tex").read_text())).get(name)
    if value is None or "\\" in value:
        sys.exit(f"README.md asks for \\num{name}, which paper/tables/numbers.tex does not define as plain text")
    return value


def refresh(text):
    text = BLOCK.sub(lambda m: m[1] + table(m[2]) + m[3], text)
    return INLINE.sub(lambda m: m[1] + number(m[2]) + m[3], text)


if __name__ == "__main__":
    text = README.read_text()
    README.write_text(refresh(text))
    print(f"README.md: refreshed {len(BLOCK.findall(text))} tables and {len(INLINE.findall(text))} numbers")
