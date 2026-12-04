"""Reuse a trained control instead of re-buying it, and keep the reuse falsifiable.

Why: the same micro control (adam, 700 steps, wt2, qat, 3 seeds) was trained EIGHT separate times in
this repo's own screens (`report()` lists the files), with means 5.4050, 5.4073, 5.4076, 5.4098,
5.4106, 5.4108, 5.4112, 5.4142 -- a 0.0092 spread, sd 0.0027. The effects the screens chase are 0.02-0.05
nats, so that spread is paid twice: once in GPU time and once in decision noise.

Two facts make the fix safe rather than a shortcut:

1. `trainer/determinism.py` measured 0.0335 spread over three identical runs with determinism off and
   BIT-IDENTICAL runs with it on, at 4.3% throughput cost. With it on, a control is a constant.
2. A control that was trained once and reused is only valid if its signature is complete. Every knob
   that changes the numbers is in KEY_FIELDS; anything missing recreates exactly the bug this repo has
   already paid for once (an arm re-bought because its rows were lost).

    python -m bench.control_cache report     # how much control training this repo has already paid
    python -m bench.control_cache probe      # one 60-step control; run twice and compare
"""

import argparse
import glob
import hashlib
import json
import pathlib

import numpy as np

KEY_FIELDS = (
    "rung",
    "train",
    "steps",
    "seed",
    "rule",
    "qat_on",
    "thresh",
    "lr_scale",
    "grad_c",
    "grad_b",
    "boundary",
    "diag_every",
    "band",
    "g_target",
    "deterministic",
    "sketch_k",
    "acts",
    "opt",
)


CODE_FILES = (
    "trainer/gctrl.py",
    "trainer/qat.py",
    "trainer/loop.py",
    "trainer/model.py",
    "trainer/steopt.py",  # the `_make_*` update rules live here, so a change to one moved no stamp
)


def code_stamp() -> str:
    """A short hash of the files that decide the NUMBERS but were never in the signature.

    Learned the hard way (2026-11-27 03:22): `trainer/gctrl.py::live_mass` was fixed to stride every
    wrapped tensor, and the controller screen "reused 9 of 9 seed-runs" -- the old, biased-sampler runs --
    because no knob had changed. The cache had no way to see the code change.
    """
    h = hashlib.sha1()
    for f in CODE_FILES:
        p = pathlib.Path(f)
        h.update(p.read_bytes() if p.exists() else b"")
    return h.hexdigest()[:12]


def signature(extra: dict | None = None, **kw):
    """A stable key for one control run. Missing knobs are an error, not a default.

    `extra` is for a screen-only knob (e.g. rule_screen's `g_s`) that changes the numbers but is not part of
    the shared schema: it joins the key when given, so two widths of the same controller cannot share a row.
    """
    missing = [f for f in KEY_FIELDS if f not in kw]
    if missing:
        raise ValueError("control signature is missing %s" % ", ".join(missing))
    key = {f: kw[f] for f in KEY_FIELDS} | dict(extra or {}) | {"code": code_stamp()}
    return json.dumps(key, sort_keys=True, default=repr)


def load(path="logs/controls.json"):
    p = pathlib.Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8")).get("controls", {})


def put(cache, sig, row, path="logs/controls.json"):
    """Store one control. Written immediately: a crash later in the screen must not cost it again."""
    cache[sig] = row
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"controls": cache}, indent=1), encoding="utf-8")
    return row


# Files whose `adam` arm really ran the default screen config (micro, 700 steps, wt2, qat, thresh
# 0.5, lr_scale 1.0). Excluded on purpose: rule_fp32 (qat off), rule_lr/lr12/lr1152 (lr_scale != 1),
# rule_boundary_ref / rule_small_pyrule / rule_ts_small (other rung), rule_thresh's t != 0.5 arms.
SAME_CONFIG = (
    "rule_aug.json",
    "rule_boundary.json",
    "rule_boundary_s.json",
    "rule_boundary_s2.json",
    "rule_combo.json",
    "rule_pyrule.json",
    "rule_screen.json",
    "rule_thresh.json",
)


def report(paths=("logs/rule_*.json",)):
    """List every banked adam control and the spread between repeat runs of the same config."""
    paid = 0
    repeats = []
    for pattern in paths:
        for f in sorted(glob.glob(pattern)):
            name = pathlib.Path(f).name
            d = json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
            for label, seeds in d.get("runs", {}).items():
                if not label.startswith("adam") or "bnd" in label:
                    continue
                vals = [s["val"] for s in seeds if s.get("val") is not None]
                if not vals:
                    continue
                paid += sum(len(s.get("curve", [])) for s in seeds)
                default = name in SAME_CONFIG and label in ("adam", "adam_t0.5")
                print(
                    "%-22s %-12s %d seeds  mean %.4f%s"
                    % (name, label, len(vals), float(np.mean(vals)), "  <- default config" if default else "")
                )
                if default:
                    repeats.append(float(np.mean(vals)))
    if repeats:
        print(
            "same config run %d times: spread %.4f nats (sd %.4f)"
            % (len(repeats), max(repeats) - min(repeats), float(np.std(repeats)))
        )
    print("control steps paid: %d = %.1f arm-equivalents of 700 steps" % (paid, paid / 700))


def probe(steps=60, det=True, seed=0, out=None):
    """Train one micro control and print a hash of its loss curve; two processes must agree."""
    if det:
        from trainer import determinism  # noqa: PLC0415  (import sets the cuBLAS workspace env)

        determinism.enable()

    # local imports: bench.rule_screen imports this module, so a top-level import would be a cycle
    from bench.rule_screen import RULES, RUNGS, run  # noqa: PLC0415
    from trainer.eval import heldout_batches  # noqa: PLC0415

    rung = RUNGS["micro"]
    ev = heldout_batches("data/shards_wt2_valid", 8, rung.train.batch_size, rung.train.seq_len)
    row = run(rung, seed, steps, RULES[0], "data/shards_wt2", ev, "cuda", qat_on=True)
    curve = np.asarray(row["curve"], dtype=np.float64)
    digest = hashlib.sha256(curve.astype(np.float32).tobytes()).hexdigest()[:16]
    print("det %s  steps %d  val %.6f  curve sha256 %s" % (det, steps, row["val"], digest))
    if out:
        pathlib.Path(out).write_text(json.dumps({"val": row["val"], "curve": curve.tolist()}), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["report", "probe"])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-det", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "report":
        report()
        return 0
    probe(args.steps, not args.no_det, args.seed, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
