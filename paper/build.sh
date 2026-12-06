#!/bin/sh
# BioTrace manuscript build.
#
#   sh paper/build.sh          # from the repository root or from paper/
#
# Behaviour:
#   1. If pdflatex is on PATH, run the usual three-pass build (pdflatex,
#      bibtex, pdflatex, pdflatex) and exit with pdflatex's status.
#   2. If pdflatex is absent, do NOT fail silently: run a structural check
#      (balanced braces, matched \begin/\end environments, every \cite key
#      present in refs.bib) and exit 0 only if that check passes.
#
# The structural check is a fallback, not a substitute for a real TeX build.

set -u

# Resolve the manuscript directory regardless of the caller's cwd.
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR" || exit 2

# Git Bash reports /c/... paths, which a native Windows Python cannot open.
# Prefer the native form when the shell supports `pwd -W`.
NATIVE_DIR=$(cd "$SCRIPT_DIR" && { pwd -W 2>/dev/null || pwd; })

if command -v pdflatex >/dev/null 2>&1; then
    echo "pdflatex found: running full build"
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    status=$?
    if [ "$status" -ne 0 ]; then
        echo "pdflatex pass 1 failed with status $status" >&2
        exit "$status"
    fi
    if command -v bibtex >/dev/null 2>&1; then
        bibtex main
        echo "bibtex status: $?"
    else
        echo "WARNING: bibtex not found; citations will render as [?]" >&2
    fi
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    status=$?
    if [ "$status" -ne 0 ]; then
        echo "pdflatex pass 2 failed with status $status" >&2
        exit "$status"
    fi
    pdflatex -interaction=nonstopmode -halt-on-error main.tex
    status=$?
    echo "pdflatex final status: $status"
    exit "$status"
fi

echo "pdflatex NOT FOUND: falling back to structural verification"
echo "  (install a TeX distribution to produce main.pdf)"

PYTHON=""
for candidate in "../.venv/Scripts/python.exe" "../.venv/bin/python" "python3" "python"; do
    if command -v "$candidate" >/dev/null 2>&1; then
        PYTHON="$candidate"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    echo "ERROR: no Python interpreter found for the structural check" >&2
    exit 2
fi

"$PYTHON" - "$NATIVE_DIR" <<'PY'
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
tex_files = [root / "main.tex"] + sorted((root / "sections").glob("*.tex"))

errors = []

def strip_comments(line: str) -> str:
    out = []
    escaped = False
    for ch in line:
        if escaped:
            out.append(ch)
            escaped = False
        elif ch == "\\":
            out.append(ch)
            escaped = True
        elif ch == "%":
            break
        else:
            out.append(ch)
    return "".join(out)

for path in tex_files:
    if not path.is_file():
        errors.append(f"{path.name}: missing")
        continue
    text = path.read_text(encoding="utf-8")
    body = "\n".join(strip_comments(line) for line in text.splitlines())

    # Braces: unescape \{ and \} first so they do not count.
    cleaned = body.replace(r"\{", "").replace(r"\}", "")
    depth = 0
    for lineno, line in enumerate(cleaned.splitlines(), 1):
        for ch in line:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth < 0:
                    errors.append(f"{path.name}:{lineno}: unmatched '}}'")
                    depth = 0
    if depth != 0:
        errors.append(f"{path.name}: unbalanced braces (depth {depth})")

    # Environments: \begin{name} / \end{name} must nest correctly.
    stack = []
    for lineno, line in enumerate(body.splitlines(), 1):
        for match in re.finditer(r"\\(begin|end)\{([^}]+)\}", line):
            kind, name = match.group(1), match.group(2)
            if kind == "begin":
                stack.append(name)
            else:
                if not stack or stack[-1] != name:
                    errors.append(
                        f"{path.name}:{lineno}: \\end{{{name}}} does not match "
                        f"{stack[-1] if stack else 'empty stack'}"
                    )
                else:
                    stack.pop()
    for name in stack:
        errors.append(f"{path.name}: unclosed environment {name}")

# Citations: every cited key must exist in refs.bib.
bib_path = root / "refs.bib"
bib_keys = set()
if bib_path.is_file():
    bib_text = bib_path.read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_text))
else:
    errors.append("refs.bib: missing")

cited = set()
for path in tex_files:
    if not path.is_file():
        continue
    text = path.read_text(encoding="utf-8")
    for group in re.findall(r"\\cite[a-zA-Z]*\{([^}]+)\}", text):
        for key in group.split(","):
            key = key.strip()
            if key:
                cited.add(key)

for key in sorted(cited - bib_keys):
    errors.append(f"cite key not in refs.bib: {key}")

if errors:
    print("STRUCTURAL CHECK FAILED")
    for err in errors:
        print("  -", err)
    sys.exit(1)

print(f"STRUCTURAL CHECK OK: {len(tex_files)} .tex files, "
      f"{len(cited)} distinct cite keys, all present in refs.bib "
      f"({len(bib_keys)} entries)")
sys.exit(0)
PY

status=$?
echo "structural check exit status: $status"
exit "$status"
