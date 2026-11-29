"""Time the real trainer step across batch x precision on one T4, and report T-MAC/s.

The 400-step probes that produced the first fp16 numbers ran at the reference rung's default batch
(8 x 512 = 4096 tokens/step). At that size a T4 spends most of the step on launches, so fp16 looked
like a 1.39x lever. This sweep asks the question properly: does throughput scale with batch, and does
fp16 pull ahead of fp32 as it grows (the signature of the tensor cores engaging)?

Every row is a real `python -m trainer.train` run of N steps, so the numbers are the production path.
"""

import json
import pathlib
import re
import shutil
import subprocess
import sys

WORK = pathlib.Path("/kaggle/working")
INPUT = pathlib.Path("/kaggle/input")
STEPS = int(__import__("os").environ.get("SWEEP_STEPS", "300"))
AMP_NAME = {"fp32": "none", "fp16": "fp16"}  # the trainer takes --amp {none,fp16}


def dirs_holding(name):
    return sorted({p.parent for p in INPUT.rglob(name)})


def code_dir():
    for d in dirs_holding("train.py"):
        if (d / "model.py").exists():
            return d
    for d in dirs_holding("train.py"):
        return d
    raise SystemExit("no code dataset attached: %s" % [str(p) for p in INPUT.iterdir()][:10])


def shards():
    cands = []
    for d in dirs_holding("manifest.json"):
        n = sum(f.stat().st_size for f in d.glob("*.bin"))
        if n:
            cands.append((n, d))
    if not cands:
        raise SystemExit("no shard dataset attached")
    cands.sort(reverse=True)
    return cands[0][1]


def package(code):
    if (code / "trainer" / "train.py").exists():
        return code
    pkg = WORK / "trainer"
    pkg.mkdir(parents=True, exist_ok=True)
    for f in code.glob("*.py"):
        shutil.copy2(f, pkg / f.name)
    (pkg / "__init__.py").touch()
    return WORK


def run(root, shard_dir, amp, batch, gpus=1):
    argv = [
        sys.executable, "-m", "trainer.train", "--rung", "reference", "--shards", str(shard_dir),
        "--steps", str(STEPS), "--qat", "acts", "--log-every", str(STEPS), "--save-every", "100000",
        "--save", str(WORK / "sweep.pt"), "--no-deterministic", "--batch", str(batch), "--amp", AMP_NAME[amp],
    ]
    if gpus > 1:
        argv += ["--gpus", str(gpus)]
    env = dict(__import__("os").environ, PYTHONPATH=str(root))
    r = subprocess.run(argv, cwd=str(root), capture_output=True, text=True, check=False, env=env)
    out = (r.stdout or "") + (r.stderr or "")
    m = re.search(r"(\d+) steps in ([0-9.]+) s -> (\d+) tok/s", out)
    if not m:
        print("FAILED amp=%s batch=%d rc=%d\n%s" % (amp, batch, r.returncode, out[-1500:]), flush=True)
        return None
    return {"amp": amp, "batch": batch, "gpus": gpus, "sec": float(m.group(2)), "tok_s": int(m.group(3))}


def main():
    code = code_dir()
    shard_dir = shards()
    root = package(code)
    print("code %s  shards %s" % (code, shard_dir), flush=True)
    rows = []
    for amp in ("fp32", "fp16"):
        for batch in (8, 16):
            for gpus in (1, 2):
                row = run(root, shard_dir, amp, batch, gpus)
                if row:
                    # 3 * params * tokens is this project's MAC convention; tok/s is global, so is MACs
                    row["tmac_s"] = 3 * 29_639_680 * batch * 512 * gpus / row["sec"] / 1e12
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    (WORK / "amp_sweep.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    best = max(rows, key=lambda r: r["tok_s"]) if rows else None
    print("BEST %s" % json.dumps(best), flush=True)


main()
