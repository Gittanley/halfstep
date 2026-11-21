"""Storage formats for a trained model: size, weight error, and whether the error falls with training.

The earlier report gave ternary's 44.5% as if it were an initial value. It is measured after training,
and it does not fall much: it is set by the quantisation rule, not by training progress. What training
changes is the model's tolerance to that error, which this harness cannot measure.

fp16 is the default store. Ternary is kept as an experimental path with its measured cost attached.

Run: python -m bench.export_formats
"""
import numpy as np

from trainer import intops
from trainer.devmlp import DeviceMLP
from trainer.q158 import DECODE

VOCAB, D, HIDDEN, TOKENS = 8192, 512, 2, 512
CHECKPOINTS = (0, 50, 200)


def layer_tensors(layer):
    lib = intops.lib()
    codes = np.zeros((layer.N, layer.K // 4), np.uint8)
    gamma = np.zeros(layer.N, np.float32)
    masters = np.zeros((layer.N, layer.K), np.float32)
    for arr, which in ((codes, 5), (gamma, 7), (masters, 4)):
        assert lib.chn_copy_d2h(intops._ptr(arr), lib.il_dev_ptr(layer._h, which), arr.nbytes) == 0
    return codes, gamma, masters


def decode_ternary(codes, gamma, rows, cols):
    q = np.empty((rows, cols), np.int8)
    for lane in range(4):
        q[:, lane::4] = DECODE[(codes >> (2 * lane)) & 3]
    return q.astype(np.float32) * gamma[:, None]


def rel_err(approx, ref):
    return float(np.abs(approx - ref).mean() / np.abs(ref).mean())


def measure(model):
    """Per-format weight error and stored size for the whole model."""
    rows = []
    for layer in [*model.layers, model.head]:
        codes, gamma, masters = layer_tensors(layer)
        rows.append({
            "n": masters.size,
            "fp16": rel_err(masters.astype(np.float16).astype(np.float32), masters),
            "int8": rel_err(_int8_round(masters), masters),
            "ternary": rel_err(decode_ternary(codes, gamma, layer.N, layer.K), masters),
            "bytes_fp16": masters.size * 2,
            "bytes_int8": masters.size,
            "bytes_ternary": codes.nbytes + gamma.nbytes,
        })
    tot = lambda key: sum(r[key] for r in rows)  # noqa: E731
    n = tot("n")
    return {
        "params": n,
        "fp16": np.mean([r["fp16"] for r in rows]),
        "int8": np.mean([r["int8"] for r in rows]),
        "ternary": np.mean([r["ternary"] for r in rows]),
        "mb_fp16": tot("bytes_fp16") / 1e6,
        "mb_int8": tot("bytes_int8") / 1e6,
        "mb_ternary": tot("bytes_ternary") / 1e6,
    }


def _int8_round(w):
    """Symmetric per-tensor int8, the standard baseline."""
    scale = np.abs(w).max() / 127.0
    return np.clip(np.rint(w / scale), -127, 127) * scale


def main():
    model = DeviceMLP(vocab=VOCAB, d=D, hidden=HIDDEN, tokens=TOKENS, seed=0, wgrad="float")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(TOKENS, D)).astype(np.float32)
    y = rng.integers(0, VOCAB, TOKENS)
    history = {}
    step = 0
    for stop in CHECKPOINTS:
        while step < stop:
            step += 1
            loss = model.step(x, y, lr=1e-3, step=step)
        history[stop] = measure(model)
        print("step %3d  loss %.4f  ternary error %.1f%%  int8 %.2f%%  fp16 %.4f%%"
              % (stop, loss if step else float("nan"), history[stop]["ternary"] * 100,
                 history[stop]["int8"] * 100, history[stop]["fp16"] * 100))

    m = history[CHECKPOINTS[-1]]
    print("\nstored size, %d parameters:" % m["params"])
    for name, mb, err in (("fp32", m["params"] * 4 / 1e6, 0.0),
                          ("fp16", m["mb_fp16"], m["fp16"]),
                          ("int8", m["mb_int8"], m["int8"]),
                          ("ternary", m["mb_ternary"], m["ternary"])):
        print("  %-8s %7.2f MB  %.3f bytes/param  weight error %6.2f%%"
              % (name, mb, mb * 1e6 / m["params"], err * 100))
    print("\n  fp16 is %.1fx smaller than fp32, ternary %.1fx; ternary error is %.0fx fp16's"
          % (m["params"] * 4 / 1e6 / m["mb_fp16"], m["params"] * 4 / 1e6 / m["mb_ternary"],
             m["ternary"] / max(m["fp16"], 1e-12)))
    print("  Weight error does not predict loss. Only a training run does that.")
    model.close()


if __name__ == "__main__":
    main()
