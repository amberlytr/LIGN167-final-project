"""Comment ratchet: no new comments in the Python and YAML under src/, scripts/ and configs/.

Counts real comments per file (tokenize, so a '#' inside a string does not count). Pragmas that a tool
reads (`# noqa`, `# type:`, `# pragma`, `# fmt:`, `# -*-`) and shebangs are exempt. Each file may hold at
most the number of comments recorded for it in configs/comment_baseline.json.

    python scripts/check_comments.py            fail if any file has more comments than its baseline
    python scripts/check_comments.py --ratchet  lower the baseline to the current counts (never raises it)
"""
import json
import sys
import tokenize
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / "configs" / "comment_baseline.json"
ROOTS = ("src", "scripts", "configs")
PRAGMAS = ("noqa", "type:", "pragma", "fmt:", "-*-", "!")


def is_pragma(comment: str) -> bool:
    return comment.lstrip("#").strip().startswith(PRAGMAS)


def count_python(path: Path) -> int:
    with open(path, "rb") as f:
        return sum(1 for tok in tokenize.tokenize(f.readline)
                   if tok.type == tokenize.COMMENT and not is_pragma(tok.string))


def count_yaml(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.lstrip().startswith("#"))


def census() -> dict[str, int]:
    out = {}
    for root in ROOTS:
        for path in sorted((REPO / root).rglob("*.py")) + sorted((REPO / root).rglob("*.yaml")):
            n = count_python(path) if path.suffix == ".py" else count_yaml(path)
            if n:
                out[str(path.relative_to(REPO))] = n
    return out


def main(argv: list[str]) -> int:
    current = census()
    if "--ratchet" in argv and not BASELINE.exists():
        BASELINE.write_text(json.dumps(current, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"baseline created: {sum(current.values())} comments in {len(current)} files")
        return 0
    base = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    over = {k: (v, base.get(k, 0)) for k, v in current.items() if v > base.get(k, 0)}
    if "--ratchet" in argv:
        if over:
            for k, (v, b) in sorted(over.items()):
                print(f"{k}: {v} comments, baseline allows {b}; cannot ratchet with new comments")
            return 1
        new = {k: min(v, current[k]) for k, v in base.items() if k in current}
        BASELINE.write_text(json.dumps(new, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"baseline: {sum(new.values())} comments in {len(new)} files")
        return 0
    if over:
        for k, (v, b) in sorted(over.items()):
            print(f"{k}: {v} comments, baseline allows {b}")
        print("comments are banned: rename or restructure the code, or record the decision in the PR description")
        return 1
    slack = sum(base[k] - current.get(k, 0) for k in base)
    note = " (baseline can be ratcheted down: --ratchet)" if slack else ""
    print(f"ok: {sum(current.values())} comments, baseline {sum(base.values())}{note}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
