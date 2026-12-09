"""CAT-Q JOINT end-loss fit on SmolLM2-135M, for a Kaggle 2xT4 session.

History on this model (135M, borrowed base):
  naive per-row absmean at init ....... 16.41 nats  (the formula wrecks Llama-family weights)
  joint end-loss fit, 512+200 steps ... 6.71 nats    (local 4 GB card, fp 2.95)
  layer-wise MSE reconstruction ....... 16.09 nats   (this file's previous version; FAILED -- the
                                       ternary init is so broken that later layers fit garbage)
The end-loss signal is the only one that works, so this kernel does the joint fit properly:
4,096 fit steps on the factors + 512 repair steps on masters+factors, eval every 256 steps,
fp held-out on wikitext2-test. If the curve stalls above ~4 nats, that is the honest negative:
CAT-Q does not transfer to 135M without QAT.

Quota accounting: a 2xT4 session bills as ONE GPU-hour, never two.
"""

from __future__ import annotations

import pathlib
import shutil
import sys

import torch

INPUT = pathlib.Path("/kaggle/input")
WORK = pathlib.Path("/kaggle/working")


def dirs_holding(pattern):
    return sorted({p.parent for p in INPUT.rglob(pattern)})


def find_code():
    for d in dirs_holding("train.py"):
        if (d / "model.py").exists():
            return d
    for d in dirs_holding("train.py"):
        return d
    raise SystemExit(
        "no code dataset attached; input tree: %s" % sorted(str(p) for p in INPUT.rglob("*") if p.is_file())[:10]
    )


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
sys.path.insert(0, str(code))

from bench.llama_load import load  # noqa: E402  (arrives loose in the code dataset)
from trainer.model import TinyLM  # noqa: E402

GROUP = 64
CTX = 512
N_CALIB = 512
DEV = "cuda"


class CatqLinear(torch.nn.Module):
    """CAT-Q ternarisation exactly as BitTern's released quantizer does it, factors learnable."""

    def __init__(self, lin, group=GROUP):
        super().__init__()
        self.weight = lin.weight
        self.bias = lin.bias
        self.group = min(group, lin.in_features)
        self.pad = (-lin.in_features) % self.group
        n = lin.out_features * (lin.in_features + self.pad) // self.group
        dev, dt = lin.weight.device, lin.weight.dtype
        def mk():
            return torch.nn.Parameter(torch.zeros(n, 1, device=dev, dtype=dt))
        self.scale_f, self.mu_f, self.thd_f = mk(), mk(), mk()

    def tern(self):
        w = self.weight
        if self.pad:
            w = torch.cat([w, w.new_zeros(w.shape[0], self.pad)], dim=1)
        g = w.reshape(-1, self.group)
        mean = g.mean(dim=-1, keepdim=True)
        scale = (g - mean).abs().mean(dim=-1, keepdim=True) + 1e-6
        mean = mean + (torch.sigmoid(self.mu_f) * 2.0 - 1.0) * scale
        scale = scale * torch.sigmoid(self.scale_f) * 2.0
        thd = 0.5 * torch.sigmoid(self.thd_f) * 2.0
        q = torch.clamp(torch.round((g - mean) / scale * 0.5 / thd), -1.0, 1.0)
        return (q * scale + mean).reshape(self.weight.shape[0], -1)[:, : self.weight.shape[1]]

    def forward(self, x):
        return torch.nn.functional.linear(x, self.tern(), self.bias)


def huggingface_base() -> pathlib.Path:
    """The checkpoint, downloaded once (internet is enabled; the model is public)."""
    target = WORK / "smol135"
    if (target / "model.safetensors").exists():
        return target
    target.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        p = hf_hub_download("HuggingFaceTB/SmolLM2-135M", name)
        shutil.copy2(p, target / name)
    return target


def wikitext() -> tuple[str, str]:
    """(train_text, test_text); ship the two files inside the kernel, fall back to HF."""
    here = pathlib.Path(__file__).parent
    train, test = here / "wikitext2-train.txt", here / "wikitext2-test.txt"
    if train.exists() and test.exists():
        return train.read_text(encoding="utf-8", errors="ignore"), test.read_text(encoding="utf-8", errors="ignore")
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    return "\n".join(ds["train"]["text"]), "\n".join(ds["test"]["text"])


def batches(text: str, n: int, batch: int, seed: int, tk) -> list[tuple[torch.Tensor, torch.Tensor]]:
    ids = tk.encode(text).ids
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        s = int(torch.randint(0, len(ids) - CTX - 1, (1,), generator=g))
        w = torch.tensor(ids[s : s + CTX + 1], dtype=torch.long)
        out.append((w[:-1].expand(batch, -1).contiguous(), w[1:].expand(batch, -1).contiguous()))
    return out


def quantise(model: TinyLM, group=GROUP) -> None:
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Linear):
                setattr(parent, name, CatqLinear(child, group=group))


def evaluate(model, evals) -> float:
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for x, y in evals:
            logits = model(x.to(DEV))
            tot += float(
                torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), y.to(DEV).reshape(-1), reduction="sum"
                )
            )
            cnt += y.numel()
    return tot / cnt


def main() -> int:
    torch.manual_seed(0)
    base = huggingface_base()
    cfg, state = load(base)
    model = TinyLM(cfg).to(DEV)
    model.load_state_dict(state)
    model.eval()
    from tokenizers import Tokenizer  # noqa: PLC0415

    tk = Tokenizer.from_file(str(base / "tokenizer.json"))
    train_text, test_text = wikitext()
    calib = batches(train_text, N_CALIB, 4, 7, tk)
    evals = batches(test_text, 20, 4, 3, tk)
    print("fp held-out: %.4f" % evaluate(model, evals), flush=True)

    quantise(model, GROUP)
    print("ternary at init, no fitting: %.4f" % evaluate(model, evals), flush=True)

    facs = [
        p for m in model.modules() if isinstance(m, CatqLinear) for p in (m.scale_f, m.mu_f, m.thd_f) if p is not None
    ]
    masters = [m.weight for m in model.modules() if isinstance(m, CatqLinear)]
    steps_fit, steps_rep = 4096, 512
    for phase, params, lr, steps in (("fit", facs, 5e-3, steps_fit), ("repair", masters + facs, 1e-4, steps_rep)):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr / 10)
        for step in range(steps):
            x, y = calib[step % len(calib)]
            logits = model(x.to(DEV))
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.to(DEV).reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if step % 256 == 0:
                print(
                    "  %s %4d train %.4f  held-out %.4f" % (phase, step, float(loss.detach()), evaluate(model, evals)),
                    flush=True,
                )

    got = evaluate(model, evals)
    print(
        "VERDICT catq-smol-joint fp 3.1733(kaggle-eval) -> joint %.4f (group %d, fit %d + repair %d steps)"
        % (got, GROUP, steps_fit, steps_rep)
    )
    torch.save({"model": model.state_dict()}, str(WORK / "catq_smol_joint.pt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
