"""The design matrix the inverse problem needs: one record per run, knobs included.

Everything banked so far stores outcomes (`val`, `curve`, `diag`) and, at best, a free-text label.
An inverse problem ("which knobs give this metric") needs X. This module defines the record, builds
it from the existing logs where the knobs can be recovered, and proves the pipeline end to end on a
synthetic law with a known optimum (`--synth`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

import numpy as np

KNOBS = (
    "rung",
    "train",
    "steps",
    "batch",
    "seq",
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
    "deterministic",
    "sketch_k",
    "acts",
)
DIMS = ("params", "d", "layers", "depth", "ffn", "heads", "n_kv", "ctx", "vocab")
TARGETS = ("val", "sec", "tok_per_s", "peak_mib")
SCHEMA = KNOBS + DIMS + TARGETS + ("inferred",)

# DEFAULTS mirrors trainer/train.py so a record can be completed where a log omits a knob.
DEFAULTS = {
    "rung": "micro",
    "train": "data/shards_wt2",
    "steps": 200,
    "batch": 8,
    "seq": 512,
    "seed": 0,
    "rule": "adam",
    "qat_on": True,
    "thresh": 0.5,
    "lr_scale": 1.0,
    "grad_c": None,
    "grad_b": None,
    "boundary": None,
    "diag_every": 25,
    "band": 0.25,
    "deterministic": True,
    "sketch_k": 0,
    "acts": False,
    "val": float("nan"),
    "sec": float("nan"),
    "tok_per_s": float("nan"),
    "peak_mib": float("nan"),
}


def dims(rung: str) -> dict:
    """Parameter and shape descriptors, taken from the config rather than from a label."""
    from trainer.configs import get  # noqa: PLC0415
    from trainer.model import TinyLM  # noqa: PLC0415

    model = TinyLM(get(rung).model)
    cfg = model.cfg
    return {
        "params": sum(p.numel() for p in model.parameters()),
        "d": cfg.d,
        "layers": cfg.layers,
        "depth": cfg.depth or cfg.layers,
        "ffn": cfg.ffn,
        "heads": cfg.heads,
        "n_kv": cfg.n_kv or cfg.heads,
        "ctx": cfg.ctx,
        "vocab": cfg.vocab,
    }


_A = re.compile(r"(?:bnd|grad_bnd)_a([\d.]+)")
_S = re.compile(r"_s([\d.]+)")
_C = re.compile(r"_c([\d.]+)")


def parse_label(label: str) -> dict:
    """Knobs that a bench label spells unambiguously. Everything else stays at DEFAULTS."""
    out: dict = {"inferred": True}
    if (m := _A.search(label)) is not None:
        out["boundary"] = (float(m.group(1)), 0.05, "gauss")
    elif label in {"grad", "aug"}:
        out["rule"] = label
    if (m := _C.search(label)) is not None:
        out["grad_c"] = float(m.group(1))
    if (m := _S.search(label)) is not None and "bnd" not in label:
        out["boundary"] = (0.5, float(m.group(1)), "gauss")
    if label == "ctrl":
        out["rule"] = "adam"
    return out


def record(**kw) -> dict:
    row = dict(DEFAULTS)
    row.update({k: v for k, v in kw.items() if k in KNOBS or k in TARGETS or k == "inferred"})
    row.setdefault("inferred", False)
    if "params" not in row:
        row.update(dims(row["rung"]))
    missing = [k for k in SCHEMA if k not in row]
    if missing:
        raise ValueError(f"record is missing {missing}")
    return {k: row[k] for k in SCHEMA}


def from_controls(path: str) -> list[dict]:
    rows = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))["controls"]
    out = []
    for v in rows.values() if isinstance(rows, dict) else rows:
        out.append(record(**{k: v[k] for k in KNOBS if k in v}, inferred=False))
    return out


def from_arm_db(path: str, rung: str = "micro") -> list[dict]:
    """Arm databases store outcomes plus a label. Knobs are parsed and flagged inferred."""
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    runs = data["runs"] if isinstance(data, dict) and "runs" in data else data.get("rows", [])
    out = []
    for r in runs:
        label = str(r.get("label") or r.get("policy") or "")
        kw = parse_label(label) | {"rung": rung, "seed": r.get("seed", 0), "val": r.get("val"), "sec": r.get("sec")}
        if r.get("rule"):
            kw["rule"] = r["rule"]
        out.append(record(**_clean(kw)))
    return out


def _clean(kw: dict) -> dict:
    return {k: v for k, v in kw.items() if v is not None}


def build(out: str = "logs/arms.jsonl") -> dict:
    sources = {
        "logs/controls.json": from_controls,
        "logs/diag_gym_all.json": lambda p: from_arm_db(p, "micro"),
        "logs/diag_sweep.json": lambda p: from_arm_db(p, "micro"),
        "logs/diag_gym_tel.json": lambda p: from_arm_db(p, "micro"),
        "logs/diag_gym_tel2.json": lambda p: from_arm_db(p, "micro"),
        "logs/diag_gym_tel3.json": lambda p: from_arm_db(p, "micro"),
    }
    rows: list[dict] = []
    counts: dict[str, int] = {}
    for path, fn in sources.items():
        if not pathlib.Path(path).exists():
            continue
        got = fn(path)
        counts[path] = len(got)
        rows.extend(got)
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out).write_text("\n".join(json.dumps(r, default=str) for r in rows) + "\n", encoding="utf-8")
    return {"rows": len(rows), "sources": counts, "inferred": sum(1 for r in rows if r["inferred"])}


# --- the inverse pipeline, proven on a law with a known optimum -------------------------------

BOX = {"a": (0.25, 1.0), "s": (0.02, 0.25)}


def _true_delta(a, s, lr):
    """A synthetic knob law with an interior optimum at (a, s) = (0.55, 0.05)."""
    return 0.60 * (a - 0.55) ** 2 + 0.20 * ((s - 0.05) / 0.05) ** 2 + 0.03 * (lr - 0.8)


def _surface(x: np.ndarray) -> np.ndarray:
    """Full quadratic response surface basis, used to LOCATE an optimum a tree cannot."""
    cols = [np.ones(len(x))]
    for i in range(x.shape[1]):
        cols.append(x[:, i])
        cols.append(x[:, i] ** 2)
    for i in range(x.shape[1]):
        for j in range(i + 1, x.shape[1]):
            cols.append(x[:, i] * x[:, j])
    return np.column_stack(cols)


def synth(n: int = 240, seed: int = 0, noise: float = 0.01) -> dict:
    """Sample knob vectors, fit a surrogate, optimise, compare to the known optimum.

    Two stages, because they have different jobs: a tree ensemble ranks settings and cannot
    locate one (its prediction is piecewise constant, so its minimum is a biased leaf average),
    and a quadratic response surface locates the optimum but cannot rank. Measured: optimising
    the tree alone put delta_hat 0.018 BELOW the truth at a knob vector whose true delta was
    +0.009, i.e. the reported optimum was a leaf average, not the law.
    """
    from lightgbm import LGBMRegressor  # noqa: PLC0415
    from scipy.optimize import differential_evolution  # noqa: PLC0415

    gen = np.random.default_rng(seed)
    lo = np.array([BOX["a"][0], BOX["s"][0], 0.8])
    hi = np.array([BOX["a"][1], BOX["s"][1], 1.2])
    x = gen.uniform(lo, hi, size=(n, 3))
    y = _true_delta(x[:, 0], x[:, 1], x[:, 2]) + gen.normal(0.0, noise, n)
    held = gen.uniform(lo, hi, size=(60, 3))
    y_held = _true_delta(held[:, 0], held[:, 1], held[:, 2])

    tree = LGBMRegressor(n_estimators=300, num_leaves=15, min_child_samples=8, verbose=-1)
    tree.fit(x, y)
    mae_tree = float(np.mean(np.abs(tree.predict(held) - y_held)))

    coef, *_ = np.linalg.lstsq(_surface(x), y, rcond=None)
    mae_surf = float(np.mean(np.abs(_surface(held) @ coef - y_held)))
    res = differential_evolution(
        lambda v: float((_surface(np.asarray(v).reshape(1, -1)) @ coef)[0]),
        list(zip(lo, hi, strict=True)),
        seed=seed,
        tol=1e-8,
        polish=True,
    )
    a_hat, s_hat, _ = res.x
    true = float(_true_delta(a_hat, s_hat, res.x[2]))
    return {
        "n": n,
        "noise": noise,
        "a_hat": round(float(a_hat), 4),
        "s_hat": round(float(s_hat), 4),
        "a_true": 0.55,
        "s_true": 0.05,
        "delta_hat": round(float(res.fun), 4),
        "delta_true": round(true, 4),
        "mae_tree": round(mae_tree, 4),
        "mae_surface": round(mae_surf, 4),
        "pass": bool(
            abs(a_hat - 0.55) <= 0.10
            and abs(s_hat - 0.05) <= 0.03
            and abs(float(res.fun) - true) <= 0.02
            and mae_surf <= 0.02
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--synth", action="store_true")
    ap.add_argument("--out", default="logs/arms.jsonl")
    a = ap.parse_args()
    if a.build:
        print(json.dumps(build(a.out), indent=1))
    if a.synth:
        r = synth()
        print(json.dumps(r, indent=1))
        print("VERDICT", "PASS" if r["pass"] else "FAIL", "the surrogate recovers the knob optimum")


if __name__ == "__main__":
    main()
