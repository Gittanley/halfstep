"""Publish the private snapshot of this repository to GitHub (and rebuild the public demo page).

The development repository has 280 commits and ~430 MiB of superseded 8 MiB artifacts, which is what made
the first push take minutes. The published copy is a single-commit snapshot of the tracked tree with the
derived artifacts left out (`ARTIFACTS.md` says which and why), so publishing again is a small delta.

    python -m tools.publish            # sync snapshot, commit, push
    python -m tools.publish --demo     # also rebuild web/halfstep.html and push it to halfstep-demo

Prerequisites: `gh` authenticated as the owning account; the demo repository already has Pages enabled.
"""

import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RELEASE = ROOT / "_tmp" / "release"
DEMO = ROOT / "_tmp" / "demo-repo"
DROP = ("model_ref_delta", "model_ref_scales", "model_ref_jit", "model_ref_newton")


def run(argv: list[str], cwd: pathlib.Path, check: bool = True) -> subprocess.CompletedProcess:
    out = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, encoding="utf-8", check=False)
    if check and out.returncode != 0:
        raise SystemExit(f"{' '.join(argv)} failed: {(out.stderr or out.stdout).strip()}")
    return out


def snapshot() -> None:
    """Mirror the tracked tree into RELEASE, minus the derived artifacts and anything no longer tracked."""
    if not (RELEASE / ".git").is_dir():
        raise SystemExit(f"{RELEASE} is not a git repository")
    keep = set()
    for name in run(["git", "ls-files"], ROOT).stdout.splitlines():
        rel = name.replace("\\", "/")
        if not rel or rel.startswith(DROP):
            continue
        dst = RELEASE / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dst)
        keep.add(rel)
    for path in RELEASE.rglob("*"):
        if (
            path.is_file()
            and ".git" not in path.parts
            and str(path.relative_to(RELEASE)).replace("\\", "/") not in keep
        ):
            path.unlink()


def push(cwd: pathlib.Path, message: str) -> bool:
    run(["git", "add", "-A"], cwd)
    if not run(["git", "status", "--porcelain"], cwd).stdout.strip():
        print(f"{cwd.name}: nothing to publish")
        return False
    run(["git", "-c", "user.email=agent@localhost", "-c", "user.name=halfstep", "commit", "-qm", message], cwd)
    run(["git", "push", "-q", "origin", "HEAD"], cwd)
    print(f"{cwd.name}: pushed {run(['git', 'rev-parse', '--short', 'HEAD'], cwd).stdout.strip()}")
    return True


def demo() -> None:
    run([sys.executable, "-m", "wasm.bundle_page"], ROOT)
    shutil.copy(ROOT / "web" / "halfstep.html", DEMO / "index.html")
    if push(DEMO, "demo: rebuild the self-contained page"):
        print("pages: https://gittanley.github.io/halfstep-demo/ (GitHub rebuilds in ~1 min)")


def main() -> None:
    snapshot()
    push(RELEASE, "halfstep: sync snapshot of the tracked tree")
    if "--demo" in sys.argv:
        demo()


if __name__ == "__main__":
    main()
