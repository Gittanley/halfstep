# FOR OWNER, LAUNCH THIS VERSION
"""Kaggle script kernel: train the 1.58-bit reference model on the deduped TinyStories shards.

Runs headless via `kaggle kernels push`. Inputs are three attached datasets:
  floatops-code        the trainer package. Kaggle flattens uploaded folders, so the modules arrive
                       as loose files; this rebuilds a `trainer` package from them before importing.
  tinystories-shards   the uint16 token shards to train on
  tinystories-valid    disjoint shards for held-out evaluation
Checkpoints and stdout land in /kaggle/working, which `kaggle kernels output` retrieves.
"""

import json
import pathlib
import shutil
import subprocess
import sys

# Replaced by tools/kaggle_drive.py at push time. The kernel runner uploads only the code file, so a
# side-car JSON is not present in the session; the config has to travel inside this script.
try:  # tools/kaggle_drive.py injects a literal here at push time
    CFG = __CONFIG__
except NameError:  # a kernel launched by hand from the UI has no injection point
    CFG = None

INPUT = pathlib.Path("/kaggle/input")
WORK = pathlib.Path("/kaggle/working")


def dirs_holding(pattern):
    """Every distinct directory under the input mount that contains a matching file.

    Kaggle mounts attached datasets at a depth that varies by runner (`/kaggle/input/<slug>` in some
    versions, `/kaggle/input/datasets/<owner>/<slug>` in others), and a hard-coded path fails with a
    confusing "not attached" message. Search by content instead.
    """
    return sorted({p.parent for p in INPUT.rglob(pattern)})


def find_code():
    for d in dirs_holding("train.py"):
        if (d / "model.py").exists() and (d / "trainer" / "train.py").exists() is False:
            return d
    for d in dirs_holding("train.py"):
        return d
    raise SystemExit(
        "no code dataset attached; input tree: %s" % sorted(str(p) for p in INPUT.rglob("*") if p.is_file())[:10]
    )


def find_cfg(name="cfg.json"):
    """The hand-launched path: a cfg.json inside the attached code dataset carries the config."""
    for d in dirs_holding(name):
        return json.loads((d / name).read_text(encoding="utf-8"))
    raise SystemExit("no config: push with tools.kaggle_drive.py, or ship a cfg.json next to the code dataset")


def find_shard_sets():
    """(train, valid) shard directories, largest first by total .bin bytes."""
    cands = []
    for d in dirs_holding("manifest.json"):
        n = sum(f.stat().st_size for f in d.glob("*.bin"))
        if n:
            cands.append((n, d))
    if not cands:
        raise SystemExit(
            "no shard dataset attached; input tree: %s" % sorted(str(p) for p in INPUT.rglob("*") if p.is_file())[:10]
        )
    cands.sort(reverse=True)
    train = cands[0][1]
    valid = cands[1][1] if len(cands) > 1 else None
    print("shard sets: %s" % [(n // 10**6, str(d)) for n, d in cands], flush=True)
    return train, valid


def ensure_trainer_package(code_dir):
    """Import path for the trainer package, rebuilding it if the dataset is flattened.

    Returns the directory to put on sys.path. Kaggle's uploader zips the *contents* of an uploaded
    folder, so `trainer/*.py` arrives as loose files at the dataset root; importing `trainer.train`
    then fails with a confusing ModuleNotFoundError. Detect both layouts.
    """
    check_stamp(code_dir)
    if (code_dir / "trainer" / "train.py").exists():
        return code_dir
    loose = list(code_dir.glob("train.py"))
    if not loose:
        raise SystemExit("no train.py in %s: %s" % (code_dir, [p.name for p in code_dir.iterdir()][:10]))
    pkg = WORK / "trainer"
    pkg.mkdir(parents=True, exist_ok=True)
    for f in code_dir.glob("*.py"):
        shutil.copy2(f, pkg / f.name)
    for f in code_dir.rglob("*.cu*"):  # .cu and .cuh; a missing header fails nvcc, not Python
        (pkg / "csrc").mkdir(exist_ok=True)
        shutil.copy2(f, pkg / "csrc" / f.name)
    (pkg / "__init__.py").touch()
    print("rebuilt trainer package from %d loose modules in %s" % (len(list(pkg.glob("*.py"))), code_dir), flush=True)
    return WORK


def check_stamp(code_dir):
    """A stale code dataset used to surface as `argument --opt: unknown optimizer 'muon_batch_noemb'`
    ten seconds in, which reads like a trainer bug rather than an old upload. Name it instead."""
    want = (CFG or {}).get("code_stamp")
    have = None
    for cand in (code_dir / "trainer" / "CODE_STAMP", code_dir / "CODE_STAMP"):
        if cand.exists():
            have = cand.read_text(encoding="utf-8").strip()
            break
    if want and have != want:
        raise SystemExit(
            "code dataset is stale: it carries %r, this push was built for %r. "
            "Run `python -m tools.kaggle_drive upload --code-only`, then push again." % (have, want)
        )


def build_int_lib(pkg_root, sm):
    """Compile the dp4a kernels for this image. Returns True when the library is usable.

    The Windows build is a shipping artefact of the local repo; Kaggle is Linux with its own CUDA, so
    the .cu sources travel with the code dataset and are compiled here. A failure is reported and the
    run continues on the fp32 path rather than dying after the data is loaded.
    """
    nvcc = shutil.which("nvcc")
    if not nvcc:
        print("no nvcc on PATH; integer path unavailable", flush=True)
        return False
    src = pathlib.Path(pkg_root) / "trainer" / "csrc" / "intgemm.cu"
    out = pathlib.Path(pkg_root) / "trainer" / "csrc" / "intgemm.so"
    cmd = [nvcc, "-O3", "-std=c++17", "-arch=sm_%d%d" % sm, "-shared", "-Xcompiler", "-fPIC", "-o", str(out), str(src)]
    print("building %s" % " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        out_err = (r.stdout or "") + "\n--stderr--\n" + (r.stderr or "")
        print("nvcc failed rc=%d: %s" % (r.returncode, out_err[:3000]), flush=True)
        return False
    print("built %s (%.1f MB)" % (out, out.stat().st_size / 1e6), flush=True)
    return True


def train_argv(cfg, shards, valid):  # noqa: PLR0912
    """The trainer command line for this config. Split out of main() to stay under the linter's
    branch limit; every option here is optional in the trainer, so an unset key simply drops."""
    argv = [
        "--rung",
        cfg["rung"],
        "--shards",
        str(shards),
        "--steps",
        str(cfg["steps"]),
        "--qat",
        cfg["qat"],
        "--log-every",
        str(cfg["log_every"]),
        "--save",
        str(WORK / "ck.pt"),
        "--save-every",
        str(cfg["save_every"]),
    ]
    if cfg.get("eval_every"):
        if valid is None:
            raise SystemExit("eval_every set but only one shard dataset is attached")
        argv += ["--eval-shards", str(valid), "--eval-every", str(cfg["eval_every"])]
    if cfg.get("gpus", 1) > 1:
        argv += ["--gpus", str(cfg["gpus"])]
    if cfg.get("batch"):
        argv += ["--batch", str(cfg["batch"])]
    if cfg.get("int"):
        argv += ["--int"]
    if cfg.get("act_ckpt"):
        argv += ["--act-ckpt"]
    if cfg.get("depth"):
        argv += ["--layers", str(cfg["layers"]), "--depth", str(cfg["depth"])]
    if cfg.get("share_attn"):
        argv += ["--share-attn"]
    if cfg.get("n_kv"):
        argv += ["--n-kv", str(cfg["n_kv"])]
    if cfg.get("qat_emb4"):
        argv += ["--qat-emb4"]
    if cfg.get("deterministic", True) is False:
        argv += ["--no-deterministic"]
    if cfg.get("opt"):
        argv += ["--opt", str(cfg["opt"])]
    if cfg.get("boundary"):
        a, s = cfg["boundary"]
        argv += ["--boundary", str(a), str(s)]
    if cfg.get("thresh"):
        argv += ["--thresh", str(cfg["thresh"])]
    if cfg.get("g_ctrl"):
        argv += ["--g-ctrl", str(cfg["g_ctrl"])]
    if cfg.get("g_open"):
        argv += ["--g-open", str(cfg["g_open"])]
    if cfg.get("lr"):
        argv += ["--lr", str(cfg["lr"])]
    if cfg.get("pos_enc", "table") != "table":
        argv += ["--pos-enc", str(cfg["pos_enc"])]
    if cfg.get("amp"):
        argv += ["--amp", "fp16"]  # the trainer takes --amp {none,fp16}, not a bare flag
    if cfg.get("until"):
        argv += ["--until", str(cfg["until"])]
    if cfg.get("resume"):
        found = sorted(INPUT.rglob("ck.pt")) + sorted(INPUT.rglob("ck.pt-*.pt"))
        if not found:
            raise SystemExit("resume requested but no checkpoint is attached")
        print("resuming from %s" % found[0], flush=True)
        argv += ["--resume", str(found[0])]
    return argv


def export(cfg):
    """Writes the deployable model next to the checkpoint, and fails loudly when it writes nothing.

    `ternary` is the form that actually runs: training drives every Linear through `ternary_ste`, so the
    fp32 masters alone score 7.02 nats against 1.42 for the quantised form (measured on the v32 hero
    checkpoint). `fp16` remains available for an unquantised run.
    """
    if cfg.get("export", "ternary") == "none":
        return
    ck = WORK / "ck.pt"
    if not ck.exists():
        raise SystemExit("export %r requested but %s was never written" % (cfg["export"], ck))
    from trainer.configs import get as get_rung
    from trainer.export import save as export_save
    from trainer.export import save_compressed as export_compressed
    from trainer.loop import load_ckpt
    from trainer.model import TinyLM

    if cfg["export"] == "ternary" and cfg.get("qat", "none") == "none":
        raise SystemExit("ternary export needs a --qat run: the fp32 masters of a plain run are the model")
    model = TinyLM(get_rung(cfg["rung"]).model)
    step, _ = load_ckpt(ck, model)
    if cfg["export"] == "ternary":
        from trainer.qat import apply_qat

        bnd = tuple(cfg["boundary"]) if cfg.get("boundary") else None
        apply_qat(
            model,
            None if cfg["qat"] == "weights" else "token",
            embed=bool(cfg.get("qat_emb4")),
            emb_bits=4 if cfg.get("qat_emb4") else None,
            boundary=bnd,
            thresh=cfg.get("thresh", 0.5),
        )
        out = WORK / "model.npz"
        export_compressed(model, out, emb_bits=8)
    else:
        out = WORK / ("model." + cfg["export"])
        export_save(model, out, cfg["export"])
    if not out.exists() or out.stat().st_size == 0:
        raise SystemExit("export %r produced no bytes at %s" % (cfg["export"], out))
    print("exported %s from step %d (%.2f MB)" % (out.name, step, out.stat().st_size / 2**20), flush=True)


def run(cfg, shards, valid):
    """Train, then export.

    --gpus N relaunches the whole run under torchrun and exits the process with the child's return
    code, so `train_main` raising SystemExit(0) is normal on a 2-GPU card. Letting that exit through
    skipped the export and v35 finished COMPLETE with no model.npz beside the checkpoint.
    """
    from trainer.train import main as train_main

    try:
        train_main(train_argv(cfg, shards, valid))
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise
    export(cfg)


def main():
    code = ensure_trainer_package(find_code())
    shards, valid = find_shard_sets()
    sys.path.insert(0, str(code))

    cfg = CFG if CFG is not None else find_cfg()
    if cfg.get("int"):
        import torch as _t

        prop = _t.cuda.get_device_properties(0) if _t.cuda.is_available() else None
        if prop is None or not build_int_lib(code, (prop.major, prop.minor)):
            raise SystemExit("int was requested but the nvcc build failed; see the error above")
    print("config  %s" % cfg, flush=True)
    print("shards  %s (%d files)" % (shards, len(list(shards.iterdir()))), flush=True)

    run(cfg, shards, valid)
    # The fetch is what costs wall time, and a full checkpoint carries the optimiser state: three
    # 355 MB files for this rung. Ship the deployable weights too so a result can be retrieved
    # without pulling the training state.
    print("done; outputs in /kaggle/working", flush=True)


if __name__ == "__main__":
    main()
