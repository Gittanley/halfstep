"""Publish this repository to GitHub, and rebuild the public one-click demo page.

The private repo `halfstep` carries the real commit history (277+ commits). One blob was rewritten out of
it (`model_ref_loop4.pt-000000.pt`, 195 MB) because GitHub refuses files over 100 MB; the checkpoint is a
derivable artifact, so its removal changes no result.

    python -m tools.publish            # commit the working tree, push the private repo
    python -m tools.publish --demo     # also rebuild web/halfstep.html and push it to halfstep-demo

Prerequisites: `gh` authenticated as the owning account; halfstep-demo already has Pages enabled.
"""

import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEMO = ROOT / "_tmp" / "demo-repo"
# runtime state that changes on every tick and has no place in a commit
SKIP = (":(exclude)_sched",)


def run(argv: list[str], cwd: pathlib.Path, check: bool = True) -> subprocess.CompletedProcess:
    out = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, encoding="utf-8", check=False)
    if check and out.returncode != 0:
        raise SystemExit(f"{' '.join(argv)} failed: {(out.stderr or out.stdout).strip()}")
    return out


def dirty(cwd: pathlib.Path) -> list[str]:
    """Files git would commit here, ignoring the runtime state named in SKIP."""
    lines = run(["git", "status", "--porcelain"], cwd).stdout.splitlines()
    return [ln for ln in lines if ln[3:].split("/")[0] not in ("_sched", "logs")]


def push(cwd: pathlib.Path, message: str | None) -> bool:
    if message is not None:
        run(["git", "add", "-A", "--", ".", *SKIP], cwd)
        if dirty(cwd):
            run(
                ["git", "-c", "user.email=agent@localhost", "-c", "user.name=halfstep", "commit", "-qm", message],
                cwd,
            )
    if dirty(cwd):
        raise SystemExit(f"{cwd.name}: working tree still dirty, refusing to publish a half-committed state")
    run(["git", "push", "-q", "origin", "HEAD"], cwd)
    print(f"{cwd.name}: pushed {run(['git', 'rev-parse', '--short', 'HEAD'], cwd).stdout.strip()}")
    return True


def demo() -> None:
    run([sys.executable, "-m", "wasm.bundle_page"], ROOT)
    shutil.copy(ROOT / "web" / "halfstep.html", DEMO / "index.html")
    push(DEMO, "demo: rebuild the self-contained page")
    print("pages: https://gittanley.github.io/halfstep-demo/ (GitHub rebuilds in ~1 min)")


def main() -> None:
    push(ROOT, "halfstep: publish the working tree")
    if "--demo" in sys.argv:
        demo()


if __name__ == "__main__":
    main()
