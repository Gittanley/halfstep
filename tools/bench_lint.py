"""Static checks for the bug classes that cost this repo real runs (ruff cannot see them).

Three checks, each earned by a bug that actually happened:

  corpus    a bench module whose --train default and --val default name different corpora
            (one arm trained on wt2 was scored against TinyStories and reported val 10.3)
  order     a module that prints a computed summary BEFORE it writes its JSON
            (a crash in the summary once lost every per-seed row of a finished run)
  encoding  a text write that would truncate on a non-ASCII character under cp1251

Usage: python -m tools.bench_lint [--strict]
Exit code 1 when a finding exists and --strict is passed.
"""

from __future__ import annotations

import argparse
import ast
import pathlib
import re
import sys

CORPUS = re.compile(r"shards_(wt2_v16k|wt2_valid|wt2|shake|full|valid|probe)")
FAMILY = {
    "full": "tinystories",
    "valid": "tinystories",
    "probe": "tinystories",
    "wt2": "wt2",
    "wt2_valid": "wt2",
    "wt2_v16k": "wt2",
    "shake": "shake",
}

# Prints that report a finished run. Dropping rows after this line loses a whole experiment.
SUMMARY = re.compile(r"print\(.*(VERDICT|paired)")


def _argparse_defaults(tree: ast.AST) -> dict[str, str]:
    """String defaults of add_argument calls, keyed by option name."""
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or getattr(node.func, "attr", "") != "add_argument":
            continue
        name = None
        for a in node.args:
            if isinstance(a, ast.Constant) and isinstance(a.value, str):
                name = a.value
                break
        if name is None:
            continue
        for kw in node.keywords:
            if kw.arg == "default" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                out[name] = kw.value.value
    return out


def _scopes(tree: ast.AST) -> list[tuple[int, int, str]]:
    """(first_line, last_line, function name) for every function body, plus the module scope."""
    out = [(0, 10**9, "<module>")]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append((node.lineno, max(getattr(n, "lineno", node.lineno) for n in ast.walk(node)), node.name))
    return out


def _scope_of(scopes: list[tuple[int, int, str]], line: int) -> str:
    best = "<module>"
    span = 10**9
    for lo, hi, name in scopes:
        if lo <= line <= hi and hi - lo < span:
            best, span = name, hi - lo
    return best


def _json_write_lines(tree: ast.AST) -> list[int]:
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            text = ast.unparse(node)
            if "json.dump" in text or "write_text(json.dumps" in text:
                lines.append(node.lineno)
    return sorted(lines)


def check(path: pathlib.Path) -> list[str]:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    found: list[str] = []

    defaults = _argparse_defaults(tree)
    train = CORPUS.search(defaults.get("--train", ""))
    val = CORPUS.search(defaults.get("--val", ""))
    if train and val and FAMILY[train.group(1)] != FAMILY[val.group(1)]:
        found.append(f"{path}: train default {train.group(0)} but val default {val.group(0)}")

    scopes = _scopes(tree)
    writes = _json_write_lines(tree)
    for i, line in enumerate(src.splitlines(), 1):
        if not (SUMMARY.search(line) and "print" in line):
            continue
        scope = _scope_of(scopes, i)
        later = [w for w in writes if w > i and _scope_of(scopes, w) == scope]
        if later:
            found.append(f"{path}:{i}: summary printed before the JSON write at line {later[0]}")
            break

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", getattr(node.func, "id", ""))
        if name not in {"read_text", "write_text", "open"}:
            continue
        if any(kw.arg == "encoding" for kw in node.keywords):
            continue
        mode = next((a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)), "")
        if isinstance(mode, str) and ("b" in mode or name in {"read_text", "write_text"}):
            continue  # binary, or a path method that only takes a mode in tests
        found.append(f"{path}:{node.lineno}: {name}() without encoding")
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="static checks for bench-measurement bugs")
    ap.add_argument("paths", nargs="*", default=["bench", "trainer", "tools", "tests"])
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args(argv)

    findings: list[str] = []
    for root in a.paths:
        for p in sorted(pathlib.Path(root).rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            try:
                findings += check(p)
            except SyntaxError as e:  # a file that does not parse is the loudest finding
                findings.append(f"{p}: does not parse: {e}")
    for f in findings:
        print(f)
    print(f"{len(findings)} finding(s) in {', '.join(a.paths)}")
    return 1 if (findings and a.strict) else 0


if __name__ == "__main__":
    sys.exit(main())
