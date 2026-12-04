"""1-bit CIFAR-10 on the repo's own quantisation: per-channel scale, weights in {-1, 0, +1}, STE.

Currency: top-1 on the test split, and packed bytes. To beat: the same network with fp32 weights.

    python -m zoo.cifar --arm ternary --epochs 1 --limit 2000    # does the path run
    python -m zoo.cifar --arm ternary --epochs 15                # the run worth quoting

The first conv stays fp32 and BatchNorm plus the classifier stay fp32, which is the standard 1-bit-weight
recipe; `packed_bytes` counts only the tensors that really are ternary, so the KiB is not a boast.
"""

from __future__ import annotations

import argparse
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
DATASETS = {"cifar10": (10, "data/cifar10"), "cifar100": (100, "data/cifar100")}


class TernConv(nn.Conv2d):
    """Per-output-channel scale, weights rounded to {-1, 0, +1} with a straight-through gradient."""

    def forward(self, x):
        s = self.weight.abs().mean((1, 2, 3), keepdim=True).clamp_min(1e-6)
        wq = torch.clamp(torch.round(self.weight / s), -1.0, 1.0) * s
        return self._conv_forward(x, self.weight + (wq - self.weight).detach(), self.bias)


def conv(ternary: bool, cin: int, cout: int) -> nn.Conv2d:
    cls = TernConv if ternary else nn.Conv2d
    return cls(cin, cout, 3, padding=1, bias=False)


def build(ternary: bool = True, classes: int = 10) -> nn.Sequential:
    return nn.Sequential(
        conv(False, 3, 64),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        conv(ternary, 64, 128),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(2),
        conv(ternary, 128, 256),
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.MaxPool2d(2),
        conv(ternary, 256, 256),
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(256, classes),
    )


def packed_bytes(model: nn.Module) -> int:
    """2 bits per ternary weight plus one fp32 scale per output channel; everything else is 4 bytes."""
    total = 0
    for m in model.modules():
        if isinstance(m, TernConv):
            total += m.weight.numel() // 4 + m.weight.shape[0] * 4
        elif isinstance(m, (nn.Conv2d, nn.Linear)):
            total += m.weight.numel() * 4 + (0 if m.bias is None else m.bias.numel() * 4)
        elif isinstance(m, nn.BatchNorm2d):
            total += 2 * m.num_features * 4
    return total


def loaders(batch: int, limit: int, workers: int, dataset: str = "cifar10"):
    aug = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    plain = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    cls, folder = DATASETS[dataset]
    db = datasets.CIFAR10 if cls == 10 else datasets.CIFAR100
    train = db(folder, train=True, download=True, transform=aug)
    test = db(folder, train=False, download=True, transform=plain)
    if limit:
        train = Subset(train, range(min(limit, len(train))))
        test = Subset(test, range(min(limit // 5, len(test))))
    return (
        DataLoader(train, batch, shuffle=True, num_workers=workers, drop_last=True),
        DataLoader(test, 256, num_workers=workers),
    )


def accuracy(model: nn.Module, loader: DataLoader, dev: str) -> float:
    model.eval()
    right = n = 0
    with torch.no_grad():
        for xb, yb in loader:
            pred = model(xb.to(dev)).argmax(1)
            right += (pred == yb.to(dev)).sum().item()
            n += yb.numel()
    model.train()
    return right / max(n, 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("ternary", "fp32"), default="ternary")
    ap.add_argument("--dataset", choices=tuple(DATASETS), default="cifar10")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0, help="train on the first N images only (smoke)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save", default="")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    dev = args.device
    train, test = loaders(args.batch, args.limit, args.workers, args.dataset)
    model = build(args.arm == "ternary", DATASETS[args.dataset][0]).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(
        f"{args.arm} on {args.dataset}: {n_par:,} params, {packed_bytes(model) / 1024:.1f} KiB packed, "
        f"{len(train.dataset):,} train / {len(test.dataset):,} test, device {dev}",
        flush=True,
    )
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = args.epochs * len(train)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        run = 0.0
        for xb, yb in train:
            loss = F.cross_entropy(model(xb.to(dev)), yb.to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
        acc = accuracy(model, test, dev)
        print(
            f"epoch {epoch:2d} loss {run / len(train):.4f} test {acc * 100:.2f}% ({(time.time() - t0) / 60:.1f} min)",
            flush=True,
        )
    bits = packed_bytes(model) * 8
    print(
        f"\nVERDICT {args.arm}: top-1 {acc * 100:.2f}%, {packed_bytes(model) / 1024:.1f} KiB "
        f"({bits / n_par:.1f} bits/param over {n_par:,} params)"
    )
    if args.save:
        torch.save({"model": model.state_dict(), "arm": args.arm, "acc": acc}, args.save)
        print(f"saved {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
