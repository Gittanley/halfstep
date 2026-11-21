"""What a trained integer model actually ships as.

The size of the network is decided by the stored format, not by the arithmetic used to train it:
ternary codes plus one float scale per output channel. This measures that artifact after training and
decodes it back to report what the quantisation costs.

Run: python -m bench.export_size
"""
import numpy as np

from trainer import intops
from trainer.devmlp import DeviceMLP
from trainer.q158 import DECODE

VOCAB, D, HIDDEN, TOKENS = 8192, 512, 2, 512


def entropy_bits(codes2):
    """Empirical entropy of the 2-bit code symbols, in bits per parameter."""
    counts = np.bincount(codes2.ravel(), minlength=4).astype(np.float64)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def unpack_codes(codes, rows, cols):
    """(rows, cols/4) packed uint8 -> int8 values in {-1,0,+1}."""
    out = np.empty((rows, cols), dtype=np.int8)
    for lane in range(4):
        out[:, lane::4] = DECODE[(codes >> (2 * lane)) & 3]
    return out


def export_layer(layer):
    """The shipped artifact: packed codes and per-channel gamma. Nothing else is needed."""
    h = layer._h
    lib = intops.lib()
    codes = np.zeros((layer.N, layer.K // 4), np.uint8)
    gamma = np.zeros(layer.N, np.float32)
    masters = np.zeros((layer.N, layer.K), np.float32)
    lib.chn_copy_d2h(intops._ptr(codes), lib.il_dev_ptr(h, 5), codes.nbytes)
    lib.chn_copy_d2h(intops._ptr(gamma), lib.il_dev_ptr(h, 7), gamma.nbytes)
    lib.chn_copy_d2h(intops._ptr(masters), lib.il_dev_ptr(h, 4), masters.nbytes)
    return codes, gamma, masters


def main():
    model = DeviceMLP(vocab=VOCAB, d=D, hidden=HIDDEN, tokens=TOKENS, seed=0, wgrad="float")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(TOKENS, D)).astype(np.float32)
    y = rng.integers(0, VOCAB, TOKENS)
    print("training 20 steps so the scales and codes are a trained state, not the initial one")
    for step in range(1, 21):
        loss = model.step(x, y, lr=1e-3, step=step)
    print("  loss at step 20: %.4f" % loss)

    layers = [*model.layers, model.head]
    n_params = sum(layer.N * layer.K for layer in layers)
    codes_bytes = sum(layer.N * (layer.K // 4) for layer in layers)
    gamma_bytes = sum(layer.N * 4 for layer in layers)

    all_codes2 = []
    rel_err = []
    for layer in layers:
        codes, gamma, masters = export_layer(layer)
        all_codes2.append(np.stack([(codes >> (2 * i)) & 3 for i in range(4)], axis=-1))
        dec = unpack_codes(codes, layer.N, layer.K).astype(np.float32) * gamma[:, None]
        rel_err.append(np.abs(dec - masters).mean() / np.abs(masters).mean())

    sym = np.concatenate([c.reshape(-1, 4) for c in all_codes2]).ravel()
    bits = entropy_bits(sym)
    entropy_bytes = int(np.ceil(bits * n_params / 8)) + gamma_bytes

    print("\nparameters: %d" % n_params)
    print("  fp32 storage        %8.2f MB   (4.00 bytes/param)" % (n_params * 4 / 1e6))
    print("  int8 storage        %8.2f MB   (1.00 bytes/param)" % (n_params / 1e6))
    print("  ternary codes       %8.2f MB   (0.25 bytes/param)" % (codes_bytes / 1e6))
    print("  + per-channel gamma %8.2f MB" % (gamma_bytes / 1e6))
    print("  shipped total       %8.2f MB   (%.3f bytes/param)"
          % ((codes_bytes + gamma_bytes) / 1e6, (codes_bytes + gamma_bytes) / n_params))
    print("  entropy coded       %8.2f MB   (%.3f bits/param, entropy %.3f)"
          % (entropy_bytes / 1e6, bits, bits))
    print("  vs fp32: %.1fx smaller | vs int8: %.1fx smaller"
          % (n_params * 4 / (codes_bytes + gamma_bytes), n_params / (codes_bytes + gamma_bytes)))
    print("\n  quantisation error of the trained weights: %.2f%% mean relative"
          % (np.mean(rel_err) * 100))
    print("  (the shipped model IS this quantised one - training precision does not change it)")
    model.close()


if __name__ == "__main__":
    main()
