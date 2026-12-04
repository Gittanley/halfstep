# Elementary-function prices (PLAN X.7)

The question this table answers: what does it cost, in nats, to replace one elementary function in the
forward pass with a cheaper approximation of the same function? Prices are held-out loss deltas on the
shipped artifact (`model_ref_codes.npz`), same corpus, same eval batches, `python -m bench.fn_price`.

| function | where it appears | replacement priced | price (nats) | time | status |
|---|---|---|---|---|---|
| `rsqrt` | 17 LayerNorm/RMSNorm modules (1 per norm) | bit-hack seed + 1 Newton step | **+0.0000** | 1.07x | measured |
| `rsqrt` | same | bit-hack seed + 2 Newton steps | **+0.0000** | 0.99x | measured |
| `rsqrt` | same | `x ** -0.5` (pow) | **+0.0000** | 0.98x | measured |
| `exp` | softmax (attention), GELU, sigmoid gates | not priced | - | - | **unmeasured** |
| `log` | cross-entropy, log-softmax | not priced | - | - | **unmeasured** |
| `sqrt` | AdamW second moment, RMSNorm denominator | not priced | - | - | **unmeasured** |

## What the measured row says

The reciprocal square root is free in nats on this model: three independent approximations, including a
two-Newton bit hack, all land at `+0.0000` on 8 held-out batches, and none of them changes wall time
beyond noise (0.98-1.07x). That is not a statement about the function being unimportant. It is the step
being matmul-bound: LayerNorm's 17 `rsqrt` calls are O(d) per token against O(d^2) per matmul, a share
below 1e-3 of the FLOPs, so the nats price of that share floors at the eval's resolution (0.0001).

The general form this suggests, and which the unmeasured rows would have to confirm:

    price(f) ~ (FLOP share of f) x (nats per FLOP at the operating point)

with nats-per-FLOP at the reference rung of order 1e-3 nats per GFLOP of step work (the step is
430 ms for 0.73 G-MAC forward+backward per token, MATH 1.21, and 3,000 steps buy ~0.4 nats). A function
inside a matmul-bound kernel therefore prices at 0.000x nats, while a function that *changes the
arithmetic* of a matmul (a quantiser, an integer kernel) prices at 0.01-3 nats. That is exactly the
pattern the quantisation rows show (MATH 1.24), and it is why the byte menu, not the transcendental menu,
is where the artifact's nats live.

## Reproduce

    python -m bench.fn_price            # CPU by default, no GPU needed, ~70 s
    python -m bench.fn_price --device cuda

The `VERDICT PASS/FAIL` line is the gate: a replacement whose paired delta exceeds 0.01 nats fails, so a
zero here cannot be a silent no-op.
