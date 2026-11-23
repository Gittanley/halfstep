"""Run the Kaggle kernel script locally against staged inputs, so a NameError costs 30 s not a session.

The kernel only ever executes inside Kaggle, which is how a missing `import sys` got past a full push
and a pushed session. This stages a fake /kaggle/input (a code dir in the flattened layout plus a small
shard set), substitutes the config, and calls the kernel's own main().

usage: python tools/kaggle_dry.py [--steps 3]
"""

import argparse
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
TMP = ROOT / "_tmp" / "kdry"


def stage(shards: str) -> pathlib.Path:
    inp = TMP / "input"
    if inp.exists():
        shutil.rmtree(inp)
    code = inp / "code"
    code.mkdir(parents=True)
    for f in (ROOT / "trainer").glob("*.py"):  # flattened layout: loose modules, as Kaggle ships them
        shutil.copy2(f, code / f.name)
    for f in (ROOT / "trainer" / "csrc").glob("*.cu"):
        (code / "csrc").mkdir(exist_ok=True)
        shutil.copy2(f, code / "csrc" / f.name)
    shutil.copytree(ROOT / shards, inp / "shards")
    return inp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--shards", default="data/shards_shake")
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--depth", type=int, default=0)
    ap.add_argument("--share-attn", action="store_true")
    ap.add_argument("--qat-emb4", action="store_true")
    args = ap.parse_args()

    inp = stage(args.shards)
    (TMP / "work").mkdir(parents=True, exist_ok=True)
    src = (ROOT / "kaggle" / "kernel" / "train.py").read_text(encoding="utf-8")
    cfg = {
        "rung": "tiny",
        "steps": args.steps,
        "qat": "acts",
        "log_every": 1,
        "save_every": 0,
        "eval_every": 0,
        "until": None,
        "resume": False,
        "deterministic": False,
        "export": "none",
        "batch": 4,
        "int": False,
        "act_ckpt": False,
        "layers": args.layers,
        "depth": args.depth,
        "share_attn": args.share_attn,
        "qat_emb4": args.qat_emb4,
    }
    src = src.replace("CFG = __CONFIG__", "CFG = %r" % (cfg,), 1)
    mod_path = TMP / "kernel_under_test.py"
    mod_path.write_text(src, encoding="utf-8")

    sys.path.insert(0, str(TMP))
    import kernel_under_test as k  # noqa: PLC0415 - written moments ago

    k.INPUT, k.WORK = inp, TMP / "work"
    k.main()
    print("kernel script ran end to end")


if __name__ == "__main__":
    main()
