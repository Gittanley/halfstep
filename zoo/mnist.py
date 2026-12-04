"""Zoo item 1: the canonical falsifier. A ternary MLP on MNIST, in KiB, against an fp32 net of the same shape.

The claim under test is not "a net can do MNIST" but "the weights being ternary costs you almost nothing":
same architecture, same steps, same seed, one arm with `ternary_ste` on the hidden layers and one without.
Whatever the gap is, it is the price of the format, and the file size is the thing you bought with it.

    python -m zoo.mnist --epochs 3                 # both arms, CPU, a few minutes
    python -m zoo.mnist --epochs 1 --limit 8000    # smoke
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from trainer.qat import ternary_ste

HID = 512
ROOT = Path("data/mnist")


class Tern(nn.Module):
    """A linear layer whose weight is quantised on the forward pass and trained by straight-through gradient."""

    def __init__(self, d_in: int, d_out: int, ternary: bool = True, dead: float = 1.0):
        super().__init__()
        self.w = nn.Parameter(torch.randn(d_out, d_in) * (1.0 / d_in**0.5))
        self.b = nn.Parameter(torch.zeros(d_out))
        self.ternary, self.dead = ternary, dead

    def forward(self, x):
        w = ternary_ste(self.w, self.dead) if self.ternary else self.w
        return F.linear(x, w, self.b)


class Net(nn.Module):
    """(784) -> 512 -> 512 -> 10. The head stays fp32, which is the rule the shipped format follows."""

    def __init__(self, ternary: bool = True, dead: float = 1.0):
        super().__init__()
        self.l1 = Tern(784, HID, ternary, dead)
        self.l2 = Tern(HID, HID, ternary, dead)
        self.head = Tern(HID, 10, False)

    def forward(self, x):
        x = x.flatten(1)
        return self.head(F.relu(self.l2(F.relu(self.l1(x)))))


def data(limit: int = 0):
    from torchvision import datasets, transforms  # noqa: PLC0415 -- keeps a torchvision import out of import time

    tf = transforms.ToTensor()
    train = datasets.MNIST(ROOT, train=True, download=True, transform=tf)
    test = datasets.MNIST(ROOT, train=False, download=True, transform=tf)
    xtr = torch.stack([train[i][0] for i in range(len(train))]).squeeze(1)
    ytr = torch.tensor([train[i][1] for i in range(len(train))])
    xte = torch.stack([test[i][0] for i in range(len(test))]).squeeze(1)
    yte = torch.tensor([test[i][1] for i in range(len(test))])
    if limit:
        xtr, ytr = xtr[:limit], ytr[:limit]
    return xtr, ytr, xte, yte


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch: int = 2000) -> float:
    model.eval()
    hits = sum((model(x[i : i + batch]).argmax(1) == y[i : i + batch]).sum().item() for i in range(0, len(x), batch))
    model.train()
    return hits / len(x)


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Shift and restroke digits the way a hand does it.

    The shipped model misread a hand-drawn `1` as `7` (the user's own digit), because MNIST digits are
    centred and normalised and a real stroke is not: a thin upright bar in the corner is off-distribution.
    Two transforms fix most of that: a shift of up to +-2 px, and a 1-px dilation or erosion of the stroke.
    """
    n = x.shape[0]
    x = x.reshape(n, 1, 28, 28)  # the loader hands out flat 784 vectors
    dy = torch.randint(-2, 3, (n,), generator=gen)
    dx = torch.randint(-2, 3, (n,), generator=gen)
    out = torch.zeros_like(x)
    for i in range(n):
        out[i] = torch.roll(x[i], shifts=(int(dy[i]), int(dx[i])), dims=(1, 2))
    # roll wraps the edge around: clear a border band so the stroke is not duplicated on the far side
    out[:, :, :2, :] = 0.0
    out[:, :, -2:, :] = 0.0
    out[:, :, :, :2] = 0.0
    out[:, :, :, -2:] = 0.0
    thick = torch.rand(n, generator=gen) < 0.25
    thin = torch.rand(n, generator=gen) < 0.25
    if bool(thick.any()):
        dil = F.max_pool2d(out[thick], 3, stride=1, padding=1)
        out[thick] = torch.maximum(out[thick], dil)
    if bool(thin.any()):
        # erosion = -(max-pool of the negated image)
        ero = -F.max_pool2d(-out[thin], 3, stride=1, padding=1)
        out[thin] = torch.minimum(out[thin], torch.clamp(ero, 0.0, 1.0))
    return out


def shift(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """A deterministic shift of the whole test set: the robustness axis augmentation is supposed to buy."""
    n = x.shape[0]
    out = torch.zeros_like(x.reshape(n, 1, 28, 28))
    src = x.reshape(n, 1, 28, 28)
    ys = slice(max(0, dy), 28 + min(0, dy))
    yd = slice(max(0, -dy), 28 + min(0, -dy))
    xs = slice(max(0, dx), 28 + min(0, dx))
    xd = slice(max(0, -dx), 28 + min(0, -dx))
    out[:, :, yd, xd] = src[:, :, ys, xs]
    return out.reshape(n, -1)


def thin(x: torch.Tensor) -> torch.Tensor:
    """One-pixel erosion: a digit drawn with a finer pen than MNIST's."""
    n = x.shape[0]
    img = x.reshape(n, 1, 28, 28)
    return torch.clamp(-F.max_pool2d(-img, 3, stride=1, padding=1), 0.0, 1.0).reshape(n, -1)


def train_arm(
    xtr,
    ytr,
    ternary: bool,
    epochs: int,
    seed: int,
    dead: float = 1.0,
    lr: float = 1e-3,
    bs: int = 128,
    aug: bool = False,
):
    torch.manual_seed(seed)
    model = Net(ternary=ternary, dead=dead)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = max(1, len(xtr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr * 3, total_steps=steps * epochs)
    gen = torch.Generator().manual_seed(seed + 1)
    for _ in range(epochs):
        order = torch.randperm(len(xtr))
        for k in range(steps):
            idx = order[k * bs : (k + 1) * bs]
            xb = augment(xtr[idx], gen) if aug else xtr[idx]
            loss = F.cross_entropy(model(xb), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return model


def packed_bytes(model: Net) -> dict:
    """Ternary hidden weights at 2 bits per weight (4 codes per byte), head at fp32, scales at fp16."""
    tern = sum(m.w.numel() for m in (model.l1, model.l2))
    head = model.head.w.numel() + model.head.b.numel()
    scales = sum(m.w.shape[0] for m in (model.l1, model.l2))
    return {
        "ternary_codes_bytes": tern // 4,
        "scales_bytes": scales * 2,
        "head_fp32_bytes": head * 4,
        "total_kib": round((tern / 4 + scales * 2 + head * 4) / 1024, 1),
        "ternary_weights": tern,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ternary vs fp32 MLP on MNIST")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="training images (0 = all 60,000)")
    ap.add_argument("--dead", type=float, default=1.0, help="dead zone in units of gamma")
    ap.add_argument("--out", default="logs/zoo_mnist.json")
    ap.add_argument("--augment", action="store_true", help="shift + restroke augmentation")
    ap.add_argument("--save", default="", help="checkpoint of the ternary arm, for --predict")
    ap.add_argument("--eval-shift", action="store_true", help="also score shifted and thinned test digits")
    args = ap.parse_args(argv)

    xtr, ytr, xte, yte = data(args.limit)
    out = {"train_images": len(xtr), "epochs": args.epochs, "dead": args.dead, "arms": {}}
    for name, ternary in (("fp32", False), ("ternary", True)):
        model = train_arm(xtr, ytr, ternary, args.epochs, seed=0, dead=args.dead, aug=args.augment)
        acc = accuracy(model, xte, yte)
        rec = {"test_acc": round(acc, 4)}
        if args.eval_shift and ternary:
            shifted = {f"{dy:+d},{dx:+d}": round(accuracy(model, shift(xte, dy, dx), yte), 4)
                       for dy, dx in ((2, 0), (0, 2), (2, 2), (-2, -2))}
            rec["shifted"] = shifted
            rec["thin"] = round(accuracy(model, thin(xte), yte), 4)
            print(f"         shifted {shifted}  thinned {rec['thin']:.4f}")
        if ternary:
            rec.update(packed_bytes(model))
            if args.save:
                Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state": model.state_dict()}, args.save)
        out["arms"][name] = rec
        print(f"{name:8s} test {acc:.4f}" + (f"  {rec['total_kib']} KiB" if ternary else ""), flush=True)
    gap = out["arms"]["fp32"]["test_acc"] - out["arms"]["ternary"]["test_acc"]
    out["gap"] = round(gap, 4)
    print(
        f"ternary costs {gap:+.4f} accuracy for {out['arms']['ternary']['total_kib']} KiB "
        f"(fp32 would be {round(packed_bytes(Net())['ternary_weights'] * 4 / 1024, 1)} KiB)"
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
