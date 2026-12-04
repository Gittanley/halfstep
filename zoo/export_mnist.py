"""Train the zoo MNIST net, save it in a packed format the WASM runtime can read, and prove the packing.

The point of the packed file is that the browser proof must be the same weights that were measured, not a
re-export that happened to look similar. So this writes the blob, then decodes it back with numpy and
compares a forward pass against the torch model: a mismatch is a bug here, not in the browser.

    python -m zoo.export_mnist                    # train 3 epochs, write web/mnist.bin
    python -m zoo.export_mnist --smoke            # 8,000 images, 1 epoch, no file written
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

from zoo.mnist import HID, Net, data, train_arm

MAGIC = b"HSM1"
VERSION = 3  # v3: fp32 row scales (fp16 cost 1.5e-3 of a logit and made parity look like a bug)
SCALE_DTYPE = np.float32


def quantise(w: torch.Tensor, dead: float) -> tuple[np.ndarray, np.ndarray]:
    """Row scale = mean|w|, codes in {-1, 0, +1} with a dead zone of `dead` gamma.

    Scales and codes are computed in torch float32, the same arithmetic `trainer.qat.ternary_ste` uses, so
    the packed blob cannot quantise a near-boundary weight differently from the model it is packing. Doing
    the mean in numpy float64 did exactly that: one weight per few thousand sits within a float32 ulp of the
    dead-zone edge, flipped code, and moved a logit by 2e-2 while every other number matched to 1e-9.
    """
    with torch.no_grad():
        wd = w.detach().float().cpu()
        gamma = wd.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
        r = wd / gamma
        codes = torch.where(r.abs() < dead, torch.zeros_like(r), torch.sign(r))
    return codes.numpy().astype(np.int8), gamma[:, 0].numpy().astype(np.float32)


def pack_codes(codes: np.ndarray) -> bytes:
    """Four codes per byte, 2 bits each: 0 -> 0b00, +1 -> 0b01, -1 -> 0b10."""
    flat = codes.reshape(-1)
    if flat.size % 4:
        raise ValueError(f"{flat.size} codes do not fill whole bytes")
    code = np.where(flat == 0, 0, np.where(flat > 0, 1, 2)).astype(np.uint8)  # 0 / +1 / -1
    packed = np.zeros(flat.size // 4, np.uint8)
    for k in range(4):
        packed |= code[k::4] << (2 * k)
    return packed.tobytes()


def unpack_codes(blob: bytes, shape: tuple[int, int]) -> np.ndarray:
    packed = np.frombuffer(blob, np.uint8)
    flat = np.empty(packed.size * 4, np.int8)
    for k in range(4):
        part = ((packed >> (2 * k)) & 0b11).astype(np.int8)
        flat[k::4] = np.where(part == 0b10, np.int8(-1), part)
    return flat.reshape(shape)


def save(model: Net, samples: tuple[np.ndarray, np.ndarray], path: Path) -> dict:
    lay = [quantise(model.l1.w, model.l1.dead), quantise(model.l2.w, model.l2.dead)]
    xs, ys = samples
    head_w = model.head.w.detach().cpu().numpy().astype(np.float32)
    head_b = model.head.b.detach().cpu().numpy().astype(np.float32)
    parts = [MAGIC, struct.pack("<5i", VERSION, 784, HID, len(xs), 10)]
    for (codes, gamma), layer in zip(lay, (model.l1, model.l2), strict=True):
        parts.append(pack_codes(codes))
        parts.append(gamma.astype(SCALE_DTYPE).tobytes())
        parts.append(layer.b.detach().cpu().numpy().astype(np.float32).tobytes())
    parts.append(head_w.tobytes())
    parts.append(head_b.tobytes())
    parts.append(xs.astype(np.uint8).tobytes())
    parts.append(ys.astype(np.uint8).tobytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(parts))
    return {
        "layers": [(c.shape, g.shape) for c, g in lay],
        "head": head_w.shape,
        "samples": len(xs),
        "bytes": path.stat().st_size,
    }


def load(path: Path) -> dict:
    data = path.read_bytes()
    if data[:4] != MAGIC:
        raise ValueError(f"bad magic in {path}")
    version, n_in, hid, n_test, n_out = struct.unpack("<5i", data[4:24])
    if version != VERSION:
        raise ValueError(f"blob version {version}, this build reads {VERSION}")
    at = 24
    layers = []
    for _ in range(2):
        n = hid * n_in // 4 if not layers else hid * hid // 4
        codes = unpack_codes(data[at : at + n], (hid, n_in if not layers else hid))
        at += n
        gb = hid * np.dtype(SCALE_DTYPE).itemsize
        gamma = np.frombuffer(data[at : at + gb], SCALE_DTYPE).astype(np.float32)
        at += gb
        bias = np.frombuffer(data[at : at + hid * 4], np.float32)
        at += hid * 4
        layers.append((codes.astype(np.float32) * gamma[:, None], bias))
    head_w = np.frombuffer(data[at : at + n_out * hid * 4], np.float32).reshape(n_out, hid)
    at += n_out * hid * 4
    head_b = np.frombuffer(data[at : at + n_out * 4], np.float32)
    at += n_out * 4
    xs = np.frombuffer(data[at : at + n_test * n_in], np.uint8).reshape(n_test, n_in).astype(np.float32) / 255.0
    at += n_test * n_in
    ys = np.frombuffer(data[at : at + n_test], np.uint8)
    return {"w": [layers[0][0], layers[1][0]], "b": [layers[0][1], layers[1][1]],
            "head_w": head_w, "head_b": head_b, "x": xs, "y": ys}


def forward(blob: dict, x: np.ndarray) -> np.ndarray:
    h = np.maximum(x @ blob["w"][0].T + blob["b"][0], 0.0)
    h = np.maximum(h @ blob["w"][1].T + blob["b"][1], 0.0)
    return h @ blob["head_w"].T + blob["head_b"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="export the zoo MNIST net to a packed blob and prove the packing")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--dead", type=float, default=0.7)
    ap.add_argument("--samples", type=int, default=64, help="test images embedded for parity and browser demo")
    ap.add_argument("--out", default="web/mnist.bin")
    ap.add_argument("--smoke", action="store_true", help="tiny run, no file")
    ap.add_argument("--augment", action="store_true", help="shift + restroke augmentation (robust to real strokes)")
    args = ap.parse_args(argv)

    xtr, ytr, xte, yte = data(8000 if args.smoke else 0)
    model = train_arm(xtr, ytr, True, 1 if args.smoke else args.epochs, seed=0, dead=args.dead,
                      aug=args.augment)
    xs = (xte[: args.samples].numpy() * 255.0).round().astype(np.uint8)
    ys = yte[: args.samples].numpy().astype(np.uint8)
    if args.smoke:
        print(f"smoke ok: trained {len(xtr)} images, {args.samples} samples prepared")
        return 0

    info = save(model, (xs, ys), Path(args.out))
    blob = load(Path(args.out))
    with torch.no_grad():
        ref = model(torch.from_numpy(blob["x"])).numpy()
    got = forward(blob, blob["x"])
    err = float(np.abs(ref - got).max())
    agree = int((ref.argmax(1) == got.argmax(1)).sum())
    print(f"packed {args.out}: {info['bytes'] / 1024:.1f} KiB, {info['samples']} samples embedded")
    print(f"parity vs torch: max |diff| {err:.2e}   argmax agree {agree}/{len(xs)}")
    print(f"packed accuracy on those samples {float((got.argmax(1) == ys).mean()):.4f}")
    if err > 1e-4 or agree != len(xs):
        print("FAIL: the packing does not reproduce the trained model")
        return 1
    print("PASS packing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
