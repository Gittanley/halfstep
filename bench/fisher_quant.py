"""Offline quantiser arms on the shipped artifact's embedding: can a derivation beat absmax?

The shipped file is 8.86 MiB, of which the tied embedding is about 4.0 MiB (8192 x 512 at int8). Post-hoc
4-bit embedding costs +0.0127 nats and visibly damages coherence; absmax sets the per-row scale to
`max|w|/T`, which is chosen to avoid clipping, not to minimise loss. With H_ii the diagonal Fisher,

    dL ~= 0.5 * sum_i H_ii (s*q_i - w_i)**2   =>   s* = sum H_ii w_i q_i / sum H_ii q_i**2

and because `q` depends on `s` the fixed point is iterated three times from the absmax start. The same H_ii
ranks rows by their loss energy, which prices a mixed-precision table (8 bits on the rows that matter,
4 on the rest) instead of the uniform allocation the byte menu already reported as being at the corner.

Arms (everything except the embedding comes from the uniform int8 build,
`model_ref_codes_int8.npz`; the adopted mixed table is `model_ref_codes.npz`):

  ship      - the shipped int8 embedding, loaded through load_compressed (reproduces 1.5042)
  i8_check  - int8 rebuilt from the ck2.pt masters, which must be bit-identical to `ship`
  q4        - 4 bits, per-row absmax
  q4_fisher - 4 bits, per-row Fisher-weighted scale (iterated)
  mix84     - 8 bits on the top 15% of rows by sum H_ii w**2, 4 bits elsewhere

Run: python -u -m bench.fisher_quant --batches 512 --gen 8
Cost: ~2 min per arm at 2.1M held-out tokens plus a few seconds of greedy text, so ~15 min for five arms.
"""

import argparse
import statistics

import numpy as np
import sentencepiece as spm
import torch

from bench.coherence import distinct_n, human_sample, max_repeat, words
from bench.generate import sample
from trainer.configs import get
from trainer.eval import heldout_batches
from trainer.export import load_compressed, save_compressed
from trainer.model import TinyLM

CKPT = "ck2.pt"
SHIP = "model_ref_codes_int8.npz"  # the uniform int8 build, i.e. the baseline these arms are measured against
TOKENIZER = "data/tokenizer/ts8k.model"
HUMAN = "data/tinystories/TinyStories-valid-clean.txt"
BATCH, SEQ = 8, 512
TOP8 = 0.15


def load_masters(model, path=CKPT):
    """Fill every parameter from the training checkpoint, so an export reads the true masters."""
    sd = torch.load(path, map_location="cpu", weights_only=True)["model"]
    model.load_state_dict({k: v for k, v in sd.items() if k in model.state_dict()})
    return model


def master_emb():
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)["model"]
    return sd["emb.weight"].float().numpy()


def quant_scaled(w, bits, H=None):
    """Per-row integer quantisation, returning the scale as well as the codes.

    `H` makes the scale Fisher-optimal instead of absmax: the fixed point of
    `s = sum H w q / sum H q**2`, iterated three times from the absmax start, because `q` depends on `s`.
    """
    top = 2 ** (bits - 1) - 1
    s = np.abs(w).max(axis=1, keepdims=True) / top
    s[s == 0] = 1.0
    if H is not None:
        for _ in range(3):
            q = np.clip(np.round(w / s), -top, top)
            den = (H * q * q).sum(axis=1, keepdims=True)
            num = (H * w * q).sum(axis=1, keepdims=True)
            s = np.where(den > 0, num / np.maximum(den, 1e-30), s)
    q = np.clip(np.round(w / s), -top, top)
    return s.astype(np.float32), q.astype(np.int8)


def quant_rows(w, bits, H=None):
    s, q = quant_scaled(w, bits, H)
    return (s * q).astype(np.float32)


def predicted_nats(w, arm, H):
    """The count of the quadratic model: 0.5 * sum_ij H_ii (arm - w)**2.

    NOT quantitative here: against measured paired deltas the ratio runs 0.3 to 11 across the sweep, so
    this number ranks candidates but cannot choose a bit allocation (docs/MEASURED.md has the table).
    """
    return float(0.5 * (H * (arm - w) ** 2).sum())


def row_energy(w, H):
    return (H * w * w).sum(axis=1)


def arm_mib(bit_per_element):
    """Real embedding bytes: every element is stored at its row's bit width, integer codes only."""
    return float(np.sum(bit_per_element)) / 8 / 2**20


def fisher(model, batches, dev, n_tok):
    """Diagonal Fisher of the tied embedding only: the head shares this tensor, so both paths count."""
    h = torch.zeros_like(model.emb.weight)
    n = 0
    for x, y in batches:
        model.zero_grad(set_to_none=True)
        model.loss(model(x.to(dev)), y.to(dev)).backward()
        h += model.emb.weight.grad.detach() ** 2
        n += 1
    model.zero_grad(set_to_none=True)
    return (h * n_tok / n).cpu().numpy()


def grad_sum(model, batches, dev):
    """Sum of dL/dE over these batches: the exact first-order coefficient of a row's quantisation error.

    The mask perturbs one row at a time, so the loss moves by g_j . dE_j to first order. That is the
    cheapest coefficient the mask can use, and unlike `fisher` it carries the sign the perturbation has.
    """
    g = torch.zeros_like(model.emb.weight)
    n = 0
    for x, y in batches:
        model.zero_grad(set_to_none=True)
        model.loss(model(x.to(dev)), y.to(dev)).backward()
        g += model.emb.weight.grad.detach()
        n += 1
    model.zero_grad(set_to_none=True)
    return (g / max(n, 1)).cpu().numpy()


@torch.no_grad()
def score(model, batches, dev, prompts, sp, n_gen):
    """Mean held-out loss over these batches, plus the generated-text metrics; per-batch losses are
    returned so two arms can be paired batch by batch (the shared batches cancel the batch variance)."""
    model.eval()
    per = []
    for x, y in batches:
        per.append(float(model.loss(model(x.to(dev)), y.to(dev))))
    texts = [
        sp.decode(sample(model, torch.tensor([sp.encode(p, out_type=int)], device=dev), n_gen, True)[0].tolist())
        for p in prompts
    ]
    toks = [words(t) for t in texts]
    d3 = statistics.fmean(distinct_n(t, 3) for t in toks)
    worst = statistics.fmean(max_repeat(t, 5) for t in toks)
    return per, d3, worst


def row_arm(w, bits_row, H=None, fisher_lo=False):
    """Quantise each row at its own bit width, returning the table and the per-row scale.

    `fisher_lo` uses the Fisher-optimal scale for the rows below 8 bits, which is what the loss cares
    about; absmax stays for the 8-bit rows, where the error is 0.06% and nothing measurable is left.
    """
    out = np.empty_like(w)
    scales = np.empty((w.shape[0], 1), dtype=np.float32)
    for b in np.unique(bits_row):
        rows = bits_row == b
        use_h = H[rows] if (fisher_lo and b < 8 and H is not None) else None
        s, q = quant_scaled(w[rows], int(b), use_h)
        out[rows] = s * q
        scales[rows] = s
    return out, scales


def build_arms(mw, H, tops, rank="fisher", fs=False, g=None):
    """Candidate tables, their per-element bit widths, and their per-row scales.

    `rank="norm"` orders rows by |w|^2 instead of Fisher energy: export has a checkpoint but no held-out
    batches, so a ranking that only needs the weights is the one that could be recomputed at export.
    """
    if rank == "grad":
        d4 = row_arm(mw, np.full(len(mw), 4), H, False)[0] - mw
        order = np.argsort(-np.abs((g * d4).sum(axis=1)))
    else:
        order = np.argsort(row_energy(mw, H) if rank == "fisher"
                           else row_energy(mw, np.ones_like(mw)))[::-1]
    arms, vecs, scales = {"ship": None}, {"ship": np.full(mw.shape, 8)}, {"ship": None}

    def add(name, bits_row, fisher_lo):
        arm, sc = row_arm(mw, bits_row, H, fisher_lo)
        arms[name] = arm
        vecs[name] = np.broadcast_to(bits_row[:, None], mw.shape)
        scales[name] = sc

    add("i8_check", np.full(len(mw), 8), False)
    add("q4", np.full(len(mw), 4), False)
    add("q4_fisher", np.full(len(mw), 4), True)
    for top in tops:
        keep = np.zeros(len(mw), dtype=bool)
        keep[order[: int(top * len(mw))]] = True
        bits_row = np.where(keep, 8, 4)
        tag = "mix84_%02d%s" % (round(top * 100), "" if rank == "fisher" else "_" + rank)
        add(tag, bits_row, False)
        if fs:
            add(tag + "_fs", bits_row, True)
    return arms, vecs, scales


def run_arms(model, mw, H, i8, batches, dev, prompts, sp, args):
    g = grad_sum(model, batches[: args.fisher_batches], dev) if args.rank == "grad" else None
    if g is not None:
        d4 = row_arm(mw, np.full(len(mw), 4), H, False)[0] - mw
        print("first-order row damage: mean %.3e, top-%d share %.2f"
              % (np.abs((g * d4).sum(axis=1)).mean(), int(TOP8 * len(mw)),
                 np.sort(np.abs((g * d4).sum(axis=1)))[::-1][: int(TOP8 * len(mw))].sum()
                 / np.abs((g * d4).sum(axis=1)).sum()), flush=True)
    arms, vecs, scales = build_arms(mw, H, args.tops, args.rank, args.fs, g)
    if args.write:
        load_masters(model)
        keep8 = np.zeros(len(mw), dtype=bool)
        energy = row_energy(mw, H)
        keep8[np.argsort(energy)[::-1][: int(args.write_top * len(mw))]] = True
        target = "mix84_%02d" % round(args.write_top * 100) + ("_fs" if args.fs else "")
        n = save_compressed(model, args.write, emb_bits=4, emb_hi=np.flatnonzero(keep8),
                            emb_scale=scales[target])
        print("wrote %s: %.2f MiB, %d rows at 8 bits, %d at 4%s"
              % (args.write, n / 2**20, keep8.sum(), (~keep8).sum(), ", Fisher scales" if args.fs else ""),
              flush=True)
        load_compressed(SHIP, model)  # the arms compare against the shipped rows, not the bare masters
    if args.only:
        keep = {"ship"}
        for wanted in args.only:
            keep.update(k for k in arms if k == wanted or k.startswith(wanted))
        arms = {k: v for k, v in arms.items() if k in keep}
    results, per_batch = {}, {}
    for name, w in arms.items():
        if w is not None:
            model.emb.weight.data.copy_(torch.from_numpy(w).to(dev))
        per, d3, worst = score(model, batches, dev, prompts, sp, args.n_gen)
        val = statistics.fmean(per)
        results[name], per_batch[name] = val, per
        line = "  %-14s val %.4f  distinct-3 %.3f  worst-5 %.1f  emb %.2f MiB" % (
            name,
            val,
            d3,
            worst,
            arm_mib(vecs[name]),
        )
        if name != "ship":
            diff = np.array([b - a for a, b in zip(per_batch["ship"], per, strict=True)])
            # the reference for a prediction is the table that actually runs, not the bare masters
            line += "   paired %+.4f +-%.4f  predicted %+.4f" % (
                diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff)), predicted_nats(i8, w, H))
        print(line, flush=True)

    base_mib = arm_mib(vecs["ship"])
    print("")
    print("cost of the MiB saved against the shipped embedding (%.2f MiB):" % base_mib, flush=True)
    for name, val in results.items():
        if name in ("ship", "i8_check"):
            continue
        saved = base_mib - arm_mib(vecs[name])
        print(
            "  %-14s saves %5.2f MiB for %+.4f nats  (%.2f MiB artifact)"
            % (name, saved, val - results["ship"], 8.86 - saved),
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=512)
    ap.add_argument("--gen", type=int, default=8)
    ap.add_argument("--n-gen", type=int, default=140)
    ap.add_argument("--fisher-batches", type=int, default=8)
    ap.add_argument(
        "--only", nargs="+", default=None, help="evaluate only these arm names (ship is always kept for the pairing)"
    )
    ap.add_argument("--rank", default="fisher", choices=["fisher", "norm", "grad"])
    ap.add_argument("--fs", action="store_true", help="also score the mixed arms with Fisher-optimal scales")
    ap.add_argument("--write", default=None, help="write the mixed table at --write-top through save_compressed")
    ap.add_argument("--write-top", type=float, default=0.15)
    ap.add_argument(
        "--tops",
        nargs="+",
        type=float,
        default=[0.10, 0.15, 0.20],
        help="fractions of rows kept at 8 bits in the mixed arms",
    )
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batches = heldout_batches("data/shards_valid", args.batches, BATCH, SEQ)
    human = human_sample(HUMAN, 1 + args.gen)
    prompts = [" ".join(s.split()[:6]) for s in human[1 : 1 + args.gen]]
    sp = spm.SentencePieceProcessor(model_file=TOKENIZER)

    model = TinyLM(get("reference").model).to(dev)
    load_compressed(SHIP, model)
    ship_emb = model.emb.weight.detach().clone()
    mw = master_emb()
    print("ship emb %.1f MiB int8; ck2 masters %s" % (ship_emb.numel() / 2**20, mw.shape), flush=True)

    H = fisher(model, batches[: args.fisher_batches], dev, args.fisher_batches * BATCH * SEQ)
    print(
        "fisher on the embedding: mean %.3e, top row energy share %.2f"
        % (H.mean(), np.sort(row_energy(mw, H))[::-1][: int(TOP8 * len(mw))].sum() / row_energy(mw, H).sum()),
        flush=True,
    )

    i8 = quant_rows(mw, 8)
    d = ship_emb.cpu().numpy().astype(np.float32)
    print(
        "i8 rebuilt bit-identical to the artifact: %s (max abs diff %.3e)"
        % (np.array_equal(i8, d), float(np.abs(i8 - d).max())),
        flush=True,
    )

    run_arms(model, mw, H, i8, batches, dev, prompts, sp, args)


if __name__ == "__main__":
    main()
