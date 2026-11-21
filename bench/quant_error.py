"""What weight error does ANY ternary scheme achieve on these distributions?

Prompted by the claim that 44% mean relative error indicates a bug, since well-trained quantised
networks supposedly reach 2-10%. That claim needs a reference point: the best possible ternary
approximation of a Gaussian-ish weight matrix, measured, rather than assumed.

Computes, per weight matrix:
  - the project's rule: alpha = mean|w|, round to nearest of {-alpha, 0, +alpha}
  - the L2-optimal alpha for that same rounding rule (numeric search)
  - the 3-level Lloyd-Max optimum (levels {-a, 0, +a}, thresholds at +-a/2, a chosen for min MSE)
  - int8 symmetric for reference
and reports MRE (sum |err| / sum |w|), MAE and RMSE, so a metric artefact can be told apart from a
real one.

Run: python -m bench.quant_error
"""
import numpy as np

from trainer.devmlp import DeviceMLP
from trainer.export import _layer_state

VOCAB, D, HIDDEN, TOKENS = 8192, 512, 2, 512


def ternary_with_alpha(w, alpha):
    return np.clip(np.rint(w / alpha), -1, 1) * alpha


def metrics(approx, ref):
    err = approx - ref
    return (float(np.abs(err).sum() / np.abs(ref).sum()),
            float(np.abs(err).mean()),
            float(np.sqrt((err ** 2).mean())))


def best_alpha(w):
    """The alpha that minimises MSE for round-to-nearest ternary on this matrix."""
    mean_abs = float(np.abs(w).mean())
    best = (np.inf, mean_abs)
    for mult in np.linspace(0.5, 2.0, 61):
        a = mean_abs * mult
        m = metrics(ternary_with_alpha(w, a), w)
        if m[2] < best[0]:
            best = (m[2], a)
    return best[1]


def int8(w):
    scale = np.abs(w).max() / 127.0
    return np.clip(np.rint(w / scale), -127, 127) * scale


def report(name, w):
    mean_abs = float(np.abs(w).mean())
    rows = [
        ("project rule alpha=mean|w|", ternary_with_alpha(w, mean_abs)),
        ("L2-optimal alpha", ternary_with_alpha(w, best_alpha(w))),
        ("int8 symmetric", int8(w)),
    ]
    print("%s  (%d x %d, std %.4f)" % (name, w.shape[0], w.shape[1], w.std()))
    for label, approx in rows:
        mre, mae, rmse = metrics(approx, w)
        print("    %-28s MRE %5.1f%%  MAE %.5f  RMSE %.5f" % (label, mre * 100, mae, rmse))


def main():
    model = DeviceMLP(vocab=VOCAB, d=D, hidden=HIDDEN, tokens=TOKENS, seed=0, wgrad="float")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(TOKENS, D)).astype(np.float32)
    y = rng.integers(0, VOCAB, TOKENS)
    for step in range(1, 101):
        model.step(x, y, lr=1e-3, step=step)
    for i, layer in enumerate([*model.layers, model.head]):
        masters, _, _ = _layer_state(layer)
        report("layer %d" % i, masters)
    model.close()
    print("\nA Gaussian matrix quantised to three levels cannot get close: with alpha = mean|w| the")
    print("error is arithmetic, not a training artefact. Compare the L2-optimal alpha row to see how")
    print("much of the 44% is the rule's fault and how much is the format's.")


if __name__ == "__main__":
    main()
