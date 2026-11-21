"""Kaggle script kernel: train the 1.58-bit reference model on the deduped TinyStories shards.

Runs headless via `kaggle kernels push`. Inputs are three attached datasets:
  floatops-code        the trainer package. Kaggle flattens uploaded folders, so the modules arrive
                       as loose files; this rebuilds a `trainer` package from them before importing.
  tinystories-shards   the uint16 token shards to train on
  tinystories-valid    disjoint shards for held-out evaluation
Checkpoints and stdout land in /kaggle/working, which `kaggle kernels output` retrieves.
"""
import pathlib
import shutil
import sys

# Replaced by tools/kaggle_drive.py at push time. The kernel runner uploads only the code file, so a
# side-car JSON is not present in the session; the config has to travel inside this script.
CFG = __CONFIG__  # replaced by tools/kaggle_drive.py at push time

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
    raise SystemExit("no code dataset attached; input tree: %s"
                     % sorted(str(p) for p in INPUT.rglob("*") if p.is_file())[:10])


def find_shard_sets():
    """(train, valid) shard directories, largest first by total .bin bytes."""
    cands = []
    for d in dirs_holding("manifest.json"):
        n = sum(f.stat().st_size for f in d.glob("*.bin"))
        if n:
            cands.append((n, d))
    if not cands:
        raise SystemExit("no shard dataset attached; input tree: %s"
                         % sorted(str(p) for p in INPUT.rglob("*") if p.is_file())[:10])
    cands.sort(reverse=True)
    train = cands[0][1]
    valid = cands[1][1] if len(cands) > 1 else None
    print("shard sets: %s" % [(n // 10 ** 6, str(d)) for n, d in cands], flush=True)
    return train, valid


def ensure_trainer_package(code_dir):
    """Import path for the trainer package, rebuilding it if the dataset is flattened.

    Returns the directory to put on sys.path. Kaggle's uploader zips the *contents* of an uploaded
    folder, so `trainer/*.py` arrives as loose files at the dataset root; importing `trainer.train`
    then fails with a confusing ModuleNotFoundError. Detect both layouts.
    """
    if (code_dir / "trainer" / "train.py").exists():
        return code_dir
    loose = list(code_dir.glob("train.py"))
    if not loose:
        raise SystemExit("no train.py in %s: %s" % (code_dir, [p.name for p in code_dir.iterdir()][:10]))
    pkg = WORK / "trainer"
    pkg.mkdir(parents=True, exist_ok=True)
    for f in code_dir.glob("*.py"):
        shutil.copy2(f, pkg / f.name)
    (pkg / "__init__.py").touch()
    print("rebuilt trainer package from %d loose modules in %s" % (len(list(pkg.glob("*.py"))), code_dir),
          flush=True)
    return WORK


def main():
    code = ensure_trainer_package(find_code())
    shards, valid = find_shard_sets()
    sys.path.insert(0, str(code))

    cfg = CFG
    print("config  %s" % cfg, flush=True)
    print("shards  %s (%d files)" % (shards, len(list(shards.iterdir()))), flush=True)

    from trainer.train import main as train_main

    argv = ["--rung", cfg["rung"],
            "--shards", str(shards),
            "--steps", str(cfg["steps"]),
            "--qat", cfg["qat"],
            "--log-every", str(cfg["log_every"]),
            "--save", str(WORK / "ck.pt"),
            "--save-every", str(cfg["save_every"])]
    if cfg.get("eval_every"):
        if valid is None:
            raise SystemExit("eval_every set but only one shard dataset is attached")
        argv += ["--eval-shards", str(valid), "--eval-every", str(cfg["eval_every"])]
    if cfg.get("deterministic", True) is False:
        # Determinism measured +4.3% on the 1650S, but on a P100 it can force a much slower
        # attention/backward kernel path: a 200-step run exceeded 30 minutes with it on.
        argv += ["--no-deterministic"]
    if cfg.get("until"):
        argv += ["--until", str(cfg["until"])]
    if cfg.get("resume"):
        found = sorted(INPUT.rglob("ck.pt")) + sorted(INPUT.rglob("ck.pt-*.pt"))
        if not found:
            raise SystemExit("resume requested but no checkpoint is attached")
        argv += ["--resume", str(found[0])]
        print("resuming from %s" % found[0], flush=True)
    train_main(argv)

    # The fetch is what costs wall time, and a full checkpoint carries the optimiser state: three
    # 355 MB files for this rung. Ship the deployable weights too so a result can be retrieved
    # without pulling the training state.
    if cfg.get("export", "fp16") != "none":
        ck = WORK / "ck.pt"
        if ck.exists():
            from trainer.configs import get as get_rung
            from trainer.export import save as export_save
            from trainer.loop import load_ckpt
            from trainer.model import TinyLM

            model = TinyLM(get_rung(cfg["rung"]).model)
            load_ckpt(ck, model)
            out = WORK / ("model." + cfg["export"])
            export_save(model, out, cfg["export"])
            print("exported %s (%.1f MB)" % (out, out.stat().st_size / 2 ** 20), flush=True)
    print("done; outputs in /kaggle/working", flush=True)


if __name__ == "__main__":
    main()
