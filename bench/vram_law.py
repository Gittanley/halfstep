"""Where the training step's VRAM goes: a four-term law, checked against the recorded peaks.

    VRAM = 16*params  +  activations(B, T, L, d)  +  4*wrapped_params*[boundary]  +  fixed

- `16*params` bytes: fp32 weights, their grads and the two Adam moments (4 copies). Muon is 12 (`--opt muon*`)
  minus the excluded embedding.
- activations are MEASURED here with `torch.autograd.graph.saved_tensors_hooks` on CPU: every tensor the
  backward pass keeps is counted once per storage. This is the biggest term and the only one that is
  a function of the batch shape.
- the boundary kernel keeps a per-weight multiplier `k` for the backward of every wrapped matrix, i.e.
  one extra fp32 copy of the ternary weights: a PREDICTION (`wrapped` 25.17M => 96.0 MiB) that the
  recorded arms confirm at 102 MiB (+6%, allocator round-up).
- `fixed` is the CUDA context plus allocator slack; it is FITTED from the recorded peaks (460 MiB on this
  WDDM machine), so it prices a new batch shape but not a new driver.

    python -m bench.vram_law            # decomposition for the reference rung
    python -m bench.vram_law --check    # assert the boundary delta prediction against the logs
"""

import sys

import torch

from trainer.configs import get
from trainer.model import TinyLM

MIB = 2.0**20
RECORDED = {"reference_none": 2127.0, "reference_boundary": 2229.0, "reference_int": 1970.0}
FIXED_MIB = 460.0


def counts(model):
    params = sum(p.numel() for p in model.parameters())
    wrapped = sum(
        p.numel()
        for n, p in model.named_parameters()
        if n.endswith(".weight") and p.dim() == 2 and "emb" not in n and "pos" not in n
    )
    return params, wrapped


def activations_mib(model, batch=8, ctx=512):
    seen = {}

    def pack(t):
        seen[id(t.untyped_storage())] = t.numel() * t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        x = torch.randint(0, 1000, (batch, ctx))
        logits = model(x)
        torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), torch.randint(0, logits.shape[-1], (batch * ctx,))
        ).backward()
    return sum(seen.values()) / MIB


def law(params, acts_mib, wrapped=0, opt="adam"):
    return 4 * params * (4 if opt == "adam" else 3) / MIB + acts_mib + 4 * wrapped / MIB + FIXED_MIB


def check():
    m = TinyLM(get("reference").model)
    params, wrapped = counts(m)
    # the preconditioner/multiplier buffer is one fp32 copy of the wrapped weights; the saved-tensor
    # hook sees MORE than that (the qat wrapper also keeps its own intermediates) while the allocator
    # reuses them, so the prediction to check is the weight copy, not the hook sum
    d_pred = 4 * wrapped / MIB
    d_meas = RECORDED["reference_boundary"] - RECORDED["reference_none"]
    print(f"boundary delta predicted {d_pred:.1f} MiB vs measured {d_meas:.1f} MiB ({d_pred / d_meas - 1:+.1%})")
    if abs(d_pred / d_meas - 1) > 0.15:
        print("VERDICT FAIL: boundary VRAM delta is off by more than 15%")
        return 1
    print("VERDICT PASS: boundary VRAM delta within 15%")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--check" in argv:
        return check()
    m = TinyLM(get("reference").model)
    params, wrapped = counts(m)
    acts = activations_mib(m)
    acts_b = acts
    print(f"params {params / 1e6:.2f}M, wrapped {wrapped / 1e6:.2f}M")
    print(f"  weights+grads+adam   {16 * params / MIB:7.1f} MiB")
    print(f"  activations (8x512)  {acts:7.1f} MiB")
    print(f"  boundary kernel      {4 * wrapped / MIB:7.1f} MiB (predicted; +6% measured)")
    print(f"  context + allocator  {FIXED_MIB:7.1f} MiB (fitted)")
    none = law(params, acts)
    bnd = law(params, acts_b, wrapped)
    print(f"  total, no boundary   {none:7.0f} MiB   (recorded {RECORDED['reference_none']:.0f})")
    print(f"  total, boundary      {bnd:7.0f} MiB   (recorded {RECORDED['reference_boundary']:.0f})")
    saved = RECORDED["reference_none"] - RECORDED["reference_int"]
    print(f"  int path saves       {saved:7.0f} MiB measured (dp4a keeps no fp32 acts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
