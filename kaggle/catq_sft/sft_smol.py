"""P12.5 first probe: warm-start SmolLM2-135M and fine-tune it QAT vs fp, paired, on wikitext.

What this settles: does OUR QAT (ternary masters trained through the STE from step 0 of the
fine-tune) recover a borrowed Llama checkpoint the way CAT-Q post-training could not? The paired
control is the same warm start WITHOUT --qat, same data/steps/lr, so the delta is the ternary
price at this horizon. The artifact format this targets is the shipped GGUF Q2 style: ternary
weights, fp16 activations, so the arm uses --qat weights (not int8 activations).

Numbers this session must produce (quota is billed per wall-clock hour; 2xT4 = ONE hour):
  fp arm    : raw SmolLM2 val at step 0, and the fine-tuned val at 3,000 steps
  qat arm   : ternarised val at step 0 (the hole), and the recovered val at 3,000 steps
  VERDICT   : val_qat - val_fp at the end, next-step advice

Data: wikitext-2-raw from HF, tokenised in-kernel with SmolLM2's tokenizer through
trainer.data.write_shards (vocab 49152 fits uint16). Both arms read the same shards.
"""

from __future__ import annotations

import dataclasses
import pathlib
import shutil
import subprocess
import sys

import torch

INPUT = pathlib.Path("/kaggle/input")
WORK = pathlib.Path("/kaggle/working")
STEPS = 3000
LR = 3e-4


def dirs_holding(pattern):
    return sorted({p.parent for p in INPUT.rglob(pattern)})


def find_code():
    for d in dirs_holding("train.py"):
        if (d / "model.py").exists():
            return d
    for d in dirs_holding("train.py"):
        return d
    raise SystemExit("no code dataset attached")


# rebuild the packages (kaggle flattens uploaded folders), then import
code = find_code()
pkg = WORK / "trainer"
if not pkg.exists():
    pkg.mkdir()
    for m in code.glob("*.py"):
        shutil.copy2(m, pkg / m.name)
bench = WORK / "bench"
if not bench.exists():
    bench.mkdir()
    for m in dirs_holding("llama_load.py"):
        shutil.copy2(m / "llama_load.py", bench / "llama_load.py")
sys.path.insert(0, str(WORK))

from bench.llama_load import load  # noqa: E402


def huggingface_base() -> pathlib.Path:
    target = WORK / "smol135"
    if (target / "model.safetensors").exists():
        return target
    target.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        p = hf_hub_download("HuggingFaceTB/SmolLM2-135M", name)
        shutil.copy2(p, target / name)
    return target


def build_shards(base: pathlib.Path) -> tuple[str, str]:
    """(train_shard_dir, valid_shard_dir), written once from the HF wikitext-2-raw text."""
    have = WORK / "shards_wiki"
    if have.exists():
        return str(have), str(WORK / "shards_wiki_valid")
    from datasets import load_dataset  # noqa: PLC0415
    from tokenizers import Tokenizer  # noqa: PLC0415

    from trainer.data import write_shards  # noqa: PLC0415

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")

    class Tok:
        def __init__(self):
            self.t = Tokenizer.from_file(str(base / "tokenizer.json"))
            self.vocab_size = 49152

        def encode(self, text):
            return self.t.encode(text).ids

    tk = Tok()
    train = "\n".join(ds["train"]["text"])
    test = "\n".join(ds["test"]["text"])
    for text, out in ((train, "shards_wiki"), (test, "shards_wiki_valid")):
        tmp = WORK / ("wiki_%s.txt" % out)
        tmp.write_text(text, encoding="utf-8")
        m = write_shards(str(tmp), tk, str(WORK / out), tokens_per_shard=100_000_000)
        tmp.unlink()
        print("shards %s: %d tokens" % (out, m["tokens"]), flush=True)
    return str(have), str(WORK / "shards_wiki_valid")


def run_arm(tag: str, qat: str, shards: str, valid: str, base: pathlib.Path) -> list[str]:
    """Run one trainer.train arm, stream its output, return the lines."""
    ckpt = str(WORK / ("smol135b_%s.pt" % tag))
    cmd = [
        sys.executable,
        "-m",
        "trainer.train",
        "--rung",
        "smol135b",
        "--warm-start",
        str(base / "warm.pt"),
        "--shards",
        shards,
        "--eval-shards",
        valid,
        "--eval-every",
        "500",
        "--eval-batches",
        "20",
        "--steps",
        str(STEPS),
        "--lr",
        repr(LR),
        "--batch",
        "8",
        "--seq",
        "512",
        "--ctx",
        "512",
        "--pos-enc",
        "rope",
        "--amp",
        "fp16",
        "--no-deterministic",
        "--save",
        ckpt,
        "--device",
        "cuda",
    ]
    if qat:
        cmd += ["--qat", qat]
    print("== arm %s: %s" % (tag, " ".join(cmd[3:])), flush=True)
    lines: list[str] = []
    proc = subprocess.Popen(
        cmd,
        cwd=str(WORK),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**dict(__import__("os").environ), "PYTHONPATH": str(WORK)},
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line.rstrip(), flush=True)
        lines.append(line)
    rc = proc.wait()
    if rc != 0:
        raise SystemExit("arm %s failed rc=%d" % (tag, rc))
    return lines


def final_val(lines: list[str]) -> float:
    vals = [float(x.split("final val")[1].split()[0]) for x in lines if "final val" in x]
    return vals[-1]


def main() -> int:
    torch.manual_seed(0)
    base = huggingface_base()
    cfg, state = load(base)
    torch.save({"model": state, "step": 0, "cfg": dataclasses.asdict(cfg)}, str(base / "warm.pt"))
    shards, valid = build_shards(base)

    qat_lines = run_arm("qat", "weights", shards, valid, base)
    fp_lines = run_arm("fp", None, shards, valid, base)
    vq, vf = final_val(qat_lines), final_val(fp_lines)
    d = vq - vf
    print("VERDICT smol135b-sft fp %.4f -> qat %.4f, delta %+.4f nats over %d steps (lr %g)" % (vf, vq, d, STEPS, LR))
    if d <= 0.05:
        print("NEXT: the ternary price is in artifact range -- proceed to export and the in-tab page")
    elif d <= 0.30:
        print("NEXT: usable but pricey -- consider more steps or --qat-emb4 trade-offs before export")
    else:
        print("NEXT: check the qat curve's slope at 3,000 steps; if still falling, extend the horizon")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
