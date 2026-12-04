"""Drive Kaggle from the CLI: upload the code and shards, push a GPU kernel, poll it, fetch checkpoints.

Usage (after `~/.kaggle/kaggle.json` exists):
    python -m kaggle.drive auth
    python -m kaggle.drive upload            # code + shards as private datasets
    python -m kaggle.drive push --steps 4200000 --qat acts --save-every 2000 --eval-every 1000
    python -m kaggle.drive status
    python -m kaggle.drive fetch             # download /kaggle/working (checkpoints)

Why a script and not notebooks: `kernels push` runs the script head to bottom with the attached
datasets, so a session is one command and its stdout is retrievable. The 9-hour session cap is handled
by --save-every plus --until: each session trains a slice, saves, and the next one resumes from it.
"""

import argparse
import hashlib
import json
import pathlib
import shutil
import sys
import tempfile

from tools import proc

ROOT = pathlib.Path(__file__).resolve().parents[1]
KAG = [sys.executable, "-m", "kaggle"]
# The training package, the tensor-core probe, and the config a hand-launched kernel reads: a UI
# "Run All" has no push-time injection, so cfg.json in the code dataset is the only config source.
CODE_FILES = ["trainer", "bench/tc_gemm.cu", "kaggle/kernel/cfg.json"]
KERNEL_SLUG = "floatops-tinystories-qat"


def code_stamp(root=ROOT):
    """sha1 over every trainer module, so a dataset left behind by an older upload is caught by name."""
    h = hashlib.sha1()
    for p in sorted((root / "trainer").rglob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def kag(args, check=True):
    out = proc.run(KAG + args, capture_output=True, text=True, cwd=str(ROOT), check=False)
    if check and out.returncode != 0:
        print(out.stdout + out.stderr)
        raise SystemExit("kaggle %s failed (rc=%d)" % (args[0], out.returncode))
    return out


def username():
    out = kag(["config", "view"], check=False)
    for line in (out.stdout + out.stderr).splitlines():
        if "username" in line and ":" in line:
            name = line.split(":", 1)[1].strip()
            if name and not name.startswith("*"):
                return name
    raise SystemExit(
        "no Kaggle credentials. Create a token at kaggle.com -> Account -> Settings ->\n"
        "Create New API Token, then put the downloaded kaggle.json at\n"
        "  %s\nNothing else is needed." % (pathlib.Path.home() / ".kaggle" / "kaggle.json")
    )


def auth(_args):
    user = username()
    probe = kag(["datasets", "list", "-m", "--search", "tinystories"], check=False)
    print("authenticated as %s" % user)
    print("api reachable: %s" % ("yes" if probe.returncode == 0 else "no"))
    print("code dataset:  %s/floatops-code" % user)
    print("data dataset:  %s/tinystories-shards" % user)


def stage_dataset(dest, dataset_id, title):
    (dest / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": title,
                "id": dataset_id,
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        )
    )


def _bump(path, msg):
    """Version the dataset, creating it only if it does not exist yet.

    Version first, deliberately: `datasets create` on an existing id exits 0 in some CLI builds and
    uploads nothing, so create-first left the kernel building against a stale bundle and printed
    success. That cost two queued sessions; every upload now also proves the file list changed.
    """
    r = kag(["datasets", "version", "-p", str(path), "--dir-mode", "zip", "-m", msg], check=False)
    if r.returncode != 0:
        first = kag(["datasets", "create", "-p", str(path), "--dir-mode", "zip"], check=False)
        if first.returncode != 0:
            tail = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()[-6:]
            raise SystemExit("dataset upload failed: " + " | ".join(tail))
        print((first.stdout or "").strip()[:300])
    else:
        print("version uploaded; poll: kaggle datasets status <id>", flush=True)


def _refuse_push_error(out):
    """The kaggle CLI exits 0 on a quota rejection, so rc is not proof of a push.

    Measured 2026-12-04: `kernels push` printed "Kernel push error: Maximum weekly GPU quota of
    30.00 hours reached." and returned 0, and the tool then printed its own success line. Nothing was
    pushed. Every push site now reads the text, not just the return code.
    """
    text = ((out.stdout or "") + (out.stderr or "")).strip()
    if "push error" not in text.lower():
        return
    reset = ""
    if "quota" in text.lower():
        # the quota table's GPU row carries the refresh time: `GPU 30.14h 0.00h 30.00h 2026-12-05T00:00:00+00:00`
        q = kag(["quota"], check=False)
        for line in ((q.stdout or "") + (q.stderr or "")).splitlines():
            cells = line.split()
            if len(cells) >= 5 and cells[0] == "GPU":
                reset = "; the GPU quota refreshes at %s" % cells[4]
    raise SystemExit("push refused: %s%s" % (" | ".join(text.splitlines()[-3:]), reset))


def upload(args):
    user = username()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        code = tmp / "code"
        code.mkdir()
        for name in CODE_FILES:
            src = ROOT / name
            if src.is_dir():
                shutil.copytree(src, code / name, ignore=shutil.ignore_patterns("__pycache__", "*.dll", "*.pyc"))
            else:
                (code / src.parent.name).mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, code / src.parent.name / src.name)
        (code / "trainer").mkdir(exist_ok=True)
        (code / "trainer" / "CODE_STAMP").write_text(code_stamp(), encoding="utf-8")
        stage_dataset(code, "%s/floatops-code" % user, "floatops code")
        print("uploading code (%d files)..." % sum(1 for _ in code.rglob("*.py")))
        _bump(code, "update")

        if args.code_only:
            print("code dataset uploaded; shards untouched")
            return

        data = tmp / "data"
        data.mkdir()
        for f in (ROOT / args.shards).iterdir():
            shutil.copy2(f, data / f.name)
        stage_dataset(data, "%s/tinystories-shards" % user, "tinystories shards uint16")
        print("uploading shards (%.0f MB)..." % (sum(f.stat().st_size for f in data.iterdir()) / 1e6))
        _bump(data, "update")
    print("datasets ready")


def _cfg_from_args(args):
    """The kernel config: --from-cfg pushes exactly the json the dry run used, otherwise the flags."""
    if args.from_cfg:
        cfg = json.loads(pathlib.Path(args.from_cfg).read_text(encoding="utf-8"))
        cfg.pop("until", None)
        return cfg
    return {
        "rung": args.rung,
        "steps": args.steps,
        "qat": args.qat,
        "log_every": args.log_every,
        "save_every": args.save_every,
        "eval_every": args.eval_every,
        "until": args.until,
        "resume": args.resume,
        "deterministic": args.deterministic,
        "export": args.export,
        "int": args.int,
        "batch": args.batch,
        "act_ckpt": args.act_ckpt,
        "gpus": args.gpus,
        "layers": args.layers,
        "depth": args.depth,
        "share_attn": args.share_attn,
        "n_kv": args.n_kv,
        "qat_emb4": args.qat_emb4,
        "opt": args.opt,
        "boundary": args.boundary,
        "thresh": args.thresh,
        "amp": args.amp,
        "g_ctrl": args.g_ctrl,
        "g_open": args.g_open,
        "lr": args.lr,
        "pos_enc": args.pos_enc,
    }


def push(args):
    user = username()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        shutil.copytree(ROOT / "kaggle" / "kernel", tmp / "kernel")
        kdir = tmp / "kernel"
        meta = json.loads((kdir / "kernel-metadata.json").read_text().replace("__USER__", user))
        meta["id"] = "%s/%s" % (user, KERNEL_SLUG)
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        cfg = _cfg_from_args(args)
        cfg["code_stamp"] = code_stamp()
        script = (kdir / "train.py").read_text()
        (kdir / "train.py").write_text(script.replace("__CONFIG__", repr(cfg)))
        out = kag(["kernels", "push", "-p", str(kdir)])
        _refuse_push_error(out)
        print(out.stdout.strip() or out.stderr.strip())
    print("kernel %s/%s pushed; poll with: python -m kaggle.drive status" % (user, KERNEL_SLUG))


def push_probe(_args):
    """Push the tensor-core probe: one T4 session, no training, prints the measured IMMA rate."""
    user = username()
    with tempfile.TemporaryDirectory() as tmpdir:
        kdir = pathlib.Path(tmpdir) / "probe"
        shutil.copytree(ROOT / "kaggle" / "tc_probe", kdir)
        meta = json.loads((kdir / "kernel-metadata.json").read_text().replace("__USER__", user))
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        out = kag(["kernels", "push", "-p", str(kdir)])
        _refuse_push_error(out)
        print(out.stdout.strip() or out.stderr.strip())
    print("probe pushed; poll with: python -m tools.kaggle_drive status-probe")


def push_kernel(args):
    """Push any kernel folder under kaggle/ that carries its own kernel-metadata.json."""
    user = username()
    src = ROOT / args.dir
    with tempfile.TemporaryDirectory() as tmpdir:
        kdir = pathlib.Path(tmpdir) / src.name
        shutil.copytree(src, kdir)
        meta = json.loads((kdir / "kernel-metadata.json").read_text(encoding="utf-8"))
        meta["id"] = meta["id"].replace("__USER__", user)
        for i, src_id in enumerate(meta.get("dataset_sources", [])):
            meta["dataset_sources"][i] = src_id.replace("__USER__", user)
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        out = kag(["kernels", "push", "-p", str(kdir)])
        _refuse_push_error(out)
        print(out.stdout.strip() or out.stderr.strip())
    print("%s pushed; check with: kaggle kernels status %s" % (meta["id"], meta["id"]))


def status(_args):
    out = kag(["kernels", "status", "%s/%s" % (username(), KERNEL_SLUG)], check=False)
    print((out.stdout + out.stderr).strip())


def status_probe(_args):
    out = kag(["kernels", "status", "%s/floatops-tc-probe" % username()], check=False)
    print((out.stdout + out.stderr).strip())


def fetch(args):
    dest = ROOT / args.out
    dest.mkdir(parents=True, exist_ok=True)
    out = kag(["kernels", "output", "%s/%s" % (username(), KERNEL_SLUG), "-p", str(dest)], check=False)
    print((out.stdout + out.stderr).strip())
    for f in sorted(dest.iterdir()):
        print("  %-28s %8.1f MB" % (f.name, f.stat().st_size / 1e6))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("auth").set_defaults(fn=auth)
    sub.add_parser("probe").set_defaults(fn=push_probe)
    sub.add_parser("status-probe").set_defaults(fn=status_probe)

    up = sub.add_parser("upload")
    up.add_argument("--shards", default="data/shards_full")
    up.add_argument("--code-only", action="store_true", help="skip the 775 MB shard re-upload")
    up.set_defaults(fn=upload)

    pu = sub.add_parser("push")
    pu.add_argument("--from-cfg", default=None, help="push this json config verbatim")
    pu.add_argument("--rung", default="reference")
    pu.add_argument("--steps", type=int, default=4_200_000, help="schedule horizon in steps")
    pu.add_argument("--until", type=int, default=None, help="stop at this step (split a session)")
    pu.add_argument("--qat", default="acts", choices=["none", "weights", "acts"])
    pu.add_argument("--log-every", type=int, default=50)
    pu.add_argument("--save-every", type=int, default=2000)
    pu.add_argument("--eval-every", type=int, default=0)
    pu.add_argument("--valid-dataset", default=None, help="extra dataset id holding the valid shards")
    pu.add_argument("--resume", action="store_true", help="resume from an attached /kaggle/input/resume")
    pu.add_argument(
        "--export",
        default="fp16",
        choices=("fp16", "fp32", "ternary", "none"),
        help="weights to export for fetching (default fp16, ~60 MB instead of 355 MB)",
    )
    pu.add_argument("--int", action="store_true", help="integer GEMM/dW/int8 head (needs nvcc in session)")
    pu.add_argument("--gpus", type=int, default=1, help="processes to launch (2 on a dual-T4 box)")
    pu.add_argument("--batch", type=int, default=0, help="batch size (0 = rung default)")
    pu.add_argument("--act-ckpt", action="store_true", help="gradient checkpointing")
    pu.add_argument("--layers", type=int, default=0, help="unique blocks (0 = rung default)")
    pu.add_argument("--depth", type=int, default=0, help="block applications (0 = layers)")
    pu.add_argument("--share-attn", action="store_true", help="one qkv+proj shared by every depth")
    pu.add_argument("--n-kv", type=int, default=0, help="KV heads; 2 is measured free at -12.5%% params")
    pu.add_argument("--qat-emb4", action="store_true", help="train the tied embedding on its 4-bit grid")
    pu.add_argument("--opt", default="", help="optimizer, e.g. rule_grad (trainer/steopt.py)")
    pu.add_argument("--g-ctrl", type=int, default=None, help="closed-loop amplitude target G (trainer/gctrl.py)")
    pu.add_argument("--g-open", type=int, default=None, help="open-loop amplitude target G, no live measurement")
    pu.add_argument("--lr", type=float, default=None, help="peak learning rate; Muon needs its own ladder")
    pu.add_argument(
        "--boundary",
        nargs=2,
        type=float,
        metavar=("A", "S"),
        default=None,
        help="ternary code boundary bump: amplitude A, width S",
    )
    pu.add_argument("--thresh", type=float, default=0.5, help="ternary dead-zone threshold")
    pu.add_argument(
        "--pos-enc",
        choices=("table", "rope", "alibi"),
        default="table",
        help="position encoding; alibi is measured -0.2819 nats at the reference rung and stores no table",
    )
    pu.add_argument(
        "--amp",
        action="store_true",
        help="fp16 autocast + GradScaler; on a T4 this is the only way to reach the fp16 tensor cores",
    )
    pu.add_argument(
        "--deterministic",
        action="store_true",
        help="keep deterministic kernels (slow on Pascal; measured to stall a 200-step run)",
    )
    pu.set_defaults(fn=push)

    pk = sub.add_parser("push-kernel", help="push kaggle/<dir> that has its own kernel-metadata.json")
    pk.add_argument("dir")
    pk.set_defaults(fn=push_kernel)

    sub.add_parser("status").set_defaults(fn=status)
    fe = sub.add_parser("fetch")
    fe.add_argument("--out", default="kaggle/out")
    fe.set_defaults(fn=fetch)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
