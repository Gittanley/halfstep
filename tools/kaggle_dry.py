"""Run the Kaggle kernel script locally against staged inputs, so a NameError costs 30 s not a session.

The kernel only ever executes inside Kaggle, which is how a missing `import sys` got past a full push
and a pushed session. This stages a fake /kaggle/input (a code dir in the flattened layout plus a small
shard set), substitutes the config, and calls the kernel's own main().

usage: python tools/kaggle_dry.py [--steps 3]
       python tools/kaggle_dry.py --from-cfg     (proves a hand-launched "Run All" finds cfg.json)
"""

import argparse
import json
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
TMP = ROOT / "_tmp" / "kdry"


def stage(shards: str, cfg_path: pathlib.Path | None = None) -> pathlib.Path:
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
    if cfg_path is not None:
        shutil.copy2(cfg_path, code / "cfg.json")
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
    ap.add_argument("--from-cfg", action="store_true", help="load a kernel config the way a hand launch does")
    ap.add_argument("--cfg-file", default="cfg.json", help="which kaggle/kernel/*.json to stage as cfg.json")
    args = ap.parse_args()

    staged_cfg = None
    if args.from_cfg:
        # the real config, shrunk only in cost: what is under test is the loading path and the levers
        cfg_json = json.loads((ROOT / "kaggle" / "kernel" / args.cfg_file).read_text(encoding="utf-8"))
        cfg_json.update(rung="tiny", steps=args.steps, batch=4, int=False, act_ckpt=False, gpus=1,
                        log_every=1, save_every=0)
        TMP.mkdir(parents=True, exist_ok=True)
        staged_cfg = TMP / "cfg_small.json"
        staged_cfg.write_text(json.dumps(cfg_json), encoding="utf-8")
    inp = stage(args.shards, staged_cfg)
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
    src = src.replace("CFG = __CONFIG__", "CFG = None" if args.from_cfg else "CFG = %r" % (cfg,), 1)
    mod_path = TMP / "kernel_under_test.py"
    mod_path.write_text(src, encoding="utf-8")

    sys.path.insert(0, str(TMP))
    import kernel_under_test as k  # noqa: PLC0415 - written moments ago

    k.INPUT, k.WORK = inp, TMP / "work"
    k.main()
    print("kernel script ran end to end")


if __name__ == "__main__":
    main()
