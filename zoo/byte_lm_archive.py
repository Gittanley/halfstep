"""Real archive bytes for a ternary byte LM, and what that costs per GB the way a submission weighs it.

A held-out loss is an estimate; this teacher-forces the model over a shard, codes every symbol with the
exact arithmetic coder in `zoo/ac.py`, and prints bytes. The model is part of the archive, so the number
that matters is `total = LM_bpc + 8 * W_bytes / 1e9` for enwik9 (W = weights at the packed ternary rate).

    python -m zoo.byte_lm_archive --model _tmp/enwik8_d384.pt --d 384 --layers 6 --n 200000
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np
import torch

from trainer.data import Shards
from trainer.qat import apply_qat
from zoo import order1
from zoo.ac import Decoder, Encoder, pick, quantise
from zoo.audio_model import build

ENWIK9_BYTES = 1_000_000_000


def symbols(model, tokens, seq: int, n: int, dev: str, batch: int = 32):
    """Yield (probs, symbol) for n bytes after `seq` bytes of context, `batch` windows per forward.

    Windows are contiguous and non-overlapping, so batching them is the same arithmetic as coding
    one at a time: the coder is serial, the forward pass need not be. This is what makes the
    100 MB run affordable (1,557 B/s serial vs matmul-bound batched).
    """
    model.eval()
    done = 0
    last = max(0, n - seq)
    with torch.no_grad():
        for base in range(0, last, seq * max(1, batch)):
            starts = list(range(base, min(base + seq * max(1, batch), last), seq))
            x = torch.from_numpy(np.stack([tokens[s : s + seq] for s in starts]).astype(np.int64)).to(dev)
            probs = torch.softmax(model(x).float(), dim=-1).cpu().numpy()
            for w, start in enumerate(starts):
                for j in range(seq):
                    yield probs[w, j], int(tokens[start + j + 1])
                    done += 1
                    if done >= n:
                        return


def symbols_dyn(model, tokens, seq: int, n: int, dev: str, lr: float, every: int = 1):
    """Like `symbols`, but the model keeps learning from the bytes it has just coded.

    Causal by construction: the parameters that code byte i depend only on bytes < i, which a decoder
    can reproduce exactly, so the adaptation costs zero archive bytes. `every` adapts once per that many
    windows, which trades ratio for speed (LTCB has no speed rule; the Hutter clock does).
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    done = 0
    for win, start in enumerate(range(0, max(0, n - seq), seq)):
        x = torch.from_numpy(tokens[start : start + seq].astype(np.int64)).to(dev)[None]
        model.eval()
        with torch.no_grad():
            probs = torch.softmax(model(x)[0].float(), -1).cpu().numpy()
        for j in range(seq):
            yield probs[j], int(tokens[start + j + 1])
            done += 1
            if done >= n:
                return
        if every and win % every == 0:
            y = torch.from_numpy(tokens[start + 1 : start + seq + 1].astype(np.int64)).to(dev)[None]
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()


class CachedCoder:
    """One KV-cached step per byte, for the prefix-only (decodable) path.

    Coding byte p reads only bytes [window_start(p), p), so every window is an independent prefix and a
    single cached step replaces a forward over the whole prefix (that forward is why this path used to
    run at 5 B/s). The encoder and the decoder call this same method at the same shapes, so both sides
    see bit-identical probabilities; the round trip is what pins it.
    """

    def __init__(self, model, seq: int, dev: str):
        self.model = model.eval()
        self.seq, self.dev = seq, dev
        self.cache = model.new_cache(batch=1, ctx=seq)

    def probs(self, p: int, prev_byte: int):
        """Feed byte p-1 and return the distribution for byte p."""
        if p % self.seq == 1:  # new window: the coder's window context restarts
            self.cache = self.model.new_cache(batch=1, ctx=self.seq)
        off = (p - 1) % self.seq
        x = torch.tensor([[prev_byte]], dtype=torch.long, device=self.dev)
        with torch.no_grad():
            logits = self.model.forward_cached_static(x, self.cache, off)
        return torch.softmax(logits[0, -1].float(), -1).cpu().numpy()


def _exact_probs(model, seq: int, n: int, dev: str, byte_at):
    """(p, probs for byte p) for p = 1..n, each from one cached step. `byte_at(i)` is decoded byte i."""
    coder = CachedCoder(model, seq, dev)
    for p in range(1, n + 1):
        yield p, coder.probs(p, int(byte_at(p - 1)))


def decode_archive(data: bytes, bits: int, model, head, seq: int, n: int, dev: str) -> bytes:
    """Rebuild n bytes from the archive, one symbol at a time, one thread, from decoded bytes only.

    Cheap because the coder's window context is truncated: coding byte p reads only bytes
    [start(p), p), all of which are already decoded, so the decoder needs a forward over a prefix
    of at most `seq` bytes rather than the whole file.
    """
    torch.set_num_threads(1)
    dec = Decoder(data, bits)
    out = bytearray(np.asarray(head[:1], np.uint8).tobytes())
    for _p, probs in _exact_probs(model, seq, n, dev, lambda i: out[i]):
        cum, total = quantise(probs)
        sym = pick(cum, dec.target(total))
        dec.update(cum[sym], cum[sym + 1], total)
        out.append(sym)
    return bytes(out[1 : n + 1])


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0912, PLR0915
    ap = argparse.ArgumentParser(description="exact archive bytes for a ternary byte LM")
    ap.add_argument("--model", required=True)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--data", default="data/shards_enwik8_test", help="comma-separated shards, concatenated in order")
    ap.add_argument("--progress-every", type=int, default=5_000_000, help="print a line every this many bytes")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32, help="windows per forward pass (coder stays serial)")
    ap.add_argument("--n", type=int, default=200_000, help="bytes to actually code")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-probs", default="", help="npz with probs and symbols, for the mixing sweep")
    ap.add_argument(
        "--raw-ratio",
        type=float,
        default=1.0,
        help="raw bytes per coded byte, for a transformed stream (WRT: 5,000,000/4,336,367 = 1.153)",
    )
    ap.add_argument("--out", default="", help="write the archive bytes here")
    ap.add_argument("--roundtrip", action="store_true", help="decode with a 1-thread decoder and compare")
    ap.add_argument(
        "--exact",
        action="store_true",
        help="code each byte from the decoded prefix only (a real, decodable archive; ~4x slower)",
    )
    ap.add_argument(
        "--fallback",
        action="store_true",
        help="also code an adaptive order-1 model and keep the smaller of the two; costs one flag byte "
        "and makes the artifact never worse than a plain counter (the LM loses badly on chaotic data)",
    )
    ap.add_argument("--dyn-lr", type=float, default=0.0, help="online learning rate during coding (0 = off)")
    ap.add_argument("--dyn-every", type=int, default=1, help="adapt once per this many windows")
    args = ap.parse_args(argv)

    dev = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    model = build(args.d, args.layers)
    apply_qat(model)  # the packed artifact is ternary; a fp32 arm would not be the thing we ship
    blob = torch.load(args.model, map_location="cpu", weights_only=True)
    model.load_state_dict(blob["state"])
    model.to(dev)
    params = sum(p.numel() for p in model.parameters())

    tokens = np.concatenate([Shards(d.strip(), cache=True).shard(0) for d in args.data.split(",")])
    if args.n >= tokens.size:  # the coder reads the byte it codes, so the last one has no symbol
        args.n = int(tokens.size) - 1
        print(f"--n past the end: coding the first {args.n:,} bytes instead")
    print(f"{params:,} params, d {args.d}, {args.layers} blocks, coding {args.n:,} of {tokens.size:,} bytes")
    if args.save_probs and args.n > 5_000_000:
        raise SystemExit("refusing: --save-probs on more than 5M symbols would need >5 GB of RAM")

    if args.exact:
        # The windowed path reads bytes after the coded position (teacher forcing), so its bits are
        # real but a decoder cannot recompute them. This path codes only from the prefix, which is
        # what a decoder has, and it is bit-reproducible: same code, same shapes, both sides.
        torch.set_num_threads(1)
        enc_x = Encoder()
        ideal_x = 0.0
        t0x = time.time()
        for p, probs in _exact_probs(model, args.seq, args.n, dev, lambda i: tokens[i]):
            cum, total = quantise(probs)
            sym = int(tokens[p])
            enc_x.write(cum[sym], cum[sym + 1], total)
            ideal_x -= math.log2(max(cum[sym + 1] - cum[sym], 1) / total)
            if args.progress_every and p % args.progress_every == 0:
                el = time.time() - t0x
                print(f"  exact {p:,} bytes  {p / el:,.0f} B/s", flush=True)
        data_x, bits_x = enc_x.finish()
        mode = "byte lm"
        if args.fallback:
            alt, alt_bits = order1.encode(tokens[1 : args.n + 1].astype(np.uint8).tobytes())
            if len(alt) < len(data_x):
                data_x, bits_x, mode = alt, alt_bits, "order-1"
            print(f"fallback: order-1 would spend {len(alt):,} bytes, keeping {mode}")
            data_x = (b"\0" if mode == "byte lm" else b"\1") + data_x
        print(
            f"exact: coded {args.n:,} bytes -> {len(data_x):,} archive bytes = "
            f"{bits_x / args.n * args.raw_ratio:.4f} bits/byte ({time.time() - t0x:.0f}s, one cached step per byte)"
        )
        if args.out:
            with open(args.out, "wb") as fh:
                fh.write(data_x)
        if args.roundtrip:
            if args.fallback:
                if mode == "order-1":
                    got = order1.decode(data_x[1:], bits_x, args.n)
                    want = tokens[1 : args.n + 1].astype(np.uint8).tobytes()
                    print(f"round trip: decoded {len(got):,} bytes, match {got == want}")
                    if got != want:
                        raise SystemExit("DECODE MISMATCH")
                    return 0
                data_x = data_x[1:]
            got = decode_archive(data_x, bits_x, model, tokens, args.seq, args.n, dev)
            want = tokens[1 : args.n + 1].astype(np.uint8).tobytes()
            print(f"round trip: decoded {len(got):,} bytes, match {got == want}")
            if got != want:
                raise SystemExit("DECODE MISMATCH")
        return 0

    # Streaming: the coder consumes one symbol at a time, so a 100 MB run never holds the probs.
    enc = Encoder()
    probs, syms, ideal, done, t0 = [], [], 0.0, 0, time.time()
    gen = (
        symbols_dyn(model, tokens, args.seq, args.n, dev, args.dyn_lr, args.dyn_every)
        if args.dyn_lr
        else symbols(model, tokens, args.seq, args.n, dev, args.batch)
    )
    if args.dyn_lr:
        print(f"dynamic evaluation: lr {args.dyn_lr:g}, one Adam step per {args.dyn_every} window(s)")
    for p, s in gen:
        cum, total = quantise(p)
        enc.write(cum[s], cum[s + 1], total)
        ideal -= math.log2(max(cum[s + 1] - cum[s], 1) / total)
        if args.save_probs:
            probs.append(p)
            syms.append(s)
        done += 1
        if args.progress_every and done % args.progress_every == 0:
            el = time.time() - t0
            print(
                f"  {done:,} bytes  {done / el:,.0f} B/s  eta {(args.n - done) / (done / el) / 60:.0f} min",
                flush=True,
            )
    t_fwd = time.time() - t0
    data, bits = enc.finish()
    if args.save_probs:
        np.savez(args.save_probs, probs=np.stack(probs).astype(np.float32), syms=np.array(syms, np.int64))
        print(f"saved {args.save_probs} ({len(syms):,} x 256 float32)")
    t_code = 0.0

    bpc = bits / done * args.raw_ratio
    w_mib = params * 0.25 / 2**20  # 2-bit codes: the packed rate measured on the shipped artifact
    total = bpc + 8 * w_mib * 2**20 / ENWIK9_BYTES
    print(
        f"coded {done:,} bytes -> {len(data):,} archive bytes = {bpc:.4f} bits/byte "
        f"(coder vs quantised ideal {bits - ideal:+.0f} bits, {t_fwd:.1f}s forward + {t_code:.1f}s coding)"
    )
    print(
        f"weights {params:,} -> {w_mib:.2f} MiB packed = {8 * w_mib * 2**20 / ENWIK9_BYTES:.4f} bits/byte "
        f"of enwik9, so total {total:.4f} bits/byte on 1e9 bytes"
    )
    if args.out:
        with open(args.out, "wb") as fh:
            fh.write(data)
        print(f"wrote {args.out} ({len(data):,} bytes)")
    if args.roundtrip:
        got = decode_archive(data, bits, model, tokens, args.seq, args.n, dev)
        want = tokens[1 : done + 1].astype(np.uint8).tobytes()
        print(f"round trip: decoded {len(got):,} bytes, match {got == want}")
        if got != want:
            raise SystemExit("DECODE MISMATCH")
    print(f"extrapolated: 100 MB -> {bpc * 1e8 / 8 / 2**20:.2f} MiB, 1 GB -> {bpc * ENWIK9_BYTES / 8 / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
