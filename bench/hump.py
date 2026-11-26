"""Does the boundary hump in `G` show up in a measurable churn statistic?

The loss is a one-hump function of the row-mean amplification `G = (1+a)/(1+a(2p-1))`: best in 11-16 and
a cliff above ~21 (`logs/knob_sweep_{a_curve,cliff,gain,s_confirm}.json`). The mechanism has to be code
churn: a larger `G` hands the weights near the switching threshold a bigger step, so more codes flip per
step. This reads the stored diag rows (`logs/diag_sweep.json`, the only table that carries both a
boundary and per-step `flip`) and asks whether the flip rate peaks where the loss does.

    python -m bench.hump
"""

import json

import numpy as np

DB = "logs/diag_sweep.json"
# p(s) measured on real weights: bump coordinate fraction at each width (see OUTLINE of MEASURED)
P_TABLE = (
    (0.01, 0.009),
    (0.02, 0.017),
    (0.05, 0.043),
    (0.085, 0.085),
    (0.10, 0.085),
    (0.15, 0.128),
    (0.25, 0.212),
    (0.30, 0.254),
)


def p_of(s):
    xs, ys = zip(*P_TABLE, strict=True)
    return float(np.interp(s, xs, ys))


def g_of(a, p):
    return (1.0 + a) / (1.0 + a * (2.0 * p - 1.0))


def rows():
    with open(DB, encoding="utf-8") as f:
        d = json.load(f)
    pol = {name: kw for name, kw in d["policies"]}
    out = []
    for r in d["rows"]:
        b = pol[r["policy"]].get("boundary")
        if not b:
            continue
        a, s = float(b[0]), float(b[1])
        diag = r["diag"]
        late = diag[-3:] if len(diag) >= 3 else diag
        out.append(
            {
                "policy": r["policy"],
                "seed": r["seed"],
                "a": a,
                "s": s,
                "p": p_of(s),
                "G": g_of(a, p_of(s)),
                "flip": float(np.mean([x["flip"] for x in late])),
                "near": float(np.mean([x["near"] for x in late])),
                "val": float(r["val"]),
            }
        )
    return out


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main():
    rs = rows()
    if not rs:
        print("no boundary rows in %s" % DB)
        return
    print("%-14s %5s %5s %8s %7s %7s %7s" % ("policy", "a", "s", "G", "flip", "near", "val"))
    for r in sorted(rs, key=lambda r: (r["G"], r["seed"])):
        print(
            "%-14s %.2f %.3f %8.2f %7.4f %7.3f %7.4f"
            % (r["policy"], r["a"], r["s"], r["G"], r["flip"], r["near"], r["val"])
        )
    # per-policy means, then rank correlation across policies
    names = sorted({r["policy"] for r in rs})
    mean = {
        n: {k: float(np.mean([r[k] for r in rs if r["policy"] == n])) for k in ("G", "flip", "near", "val")}
        for n in names
    }
    print("\n%-14s %8s %7s %7s %7s" % ("policy mean", "G", "flip", "near", "val"))
    for n in sorted(names, key=lambda n: mean[n]["G"]):
        print("%-14s %8.2f %7.4f %7.3f %7.4f" % (n, mean[n]["G"], mean[n]["flip"], mean[n]["near"], mean[n]["val"]))
    g = [mean[n]["G"] for n in names]
    print(
        "\nacross %d boundary policies: corr(G, flip) %+.3f  corr(G, val) %+.3f  corr(flip, val) %+.3f"
        % (
            len(names),
            corr(g, [mean[n]["flip"] for n in names]),
            corr(g, [mean[n]["val"] for n in names]),
            corr([mean[n]["flip"] for n in names], [mean[n]["val"] for n in names]),
        )
    )


if __name__ == "__main__":
    main()
