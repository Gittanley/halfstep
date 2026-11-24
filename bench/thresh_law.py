"""Is 0.5 the right ternary dead zone when the row scale is free?

BitNet fixes `t = 0.5` in `round(w/gamma)` with `gamma = mean|w|`. This measures, per weight matrix,
the dead zone that minimises reconstruction MSE when the per-row scale is re-fitted in closed form
(`gamma = sum|w| over nonzeros / count`), and compares it to 0.5.
"""

from __future__ import annotations

import json

import numpy as np
import torch

TS = np.arange(0.30, 1.001, 0.01)


def damage(w: np.ndarray, t: float) -> np.ndarray:
    """Mean squared reconstruction error per row at dead zone `t`."""
    a = np.abs(w)
    r = a / a.mean(axis=1, keepdims=True)
    nz = r >= t
    n = np.maximum(nz.sum(axis=1), 1)
    gamma = (np.where(nz, a, 0.0).sum(axis=1) / n)[:, None]
    return ((w - np.where(nz, np.sign(w), 0.0) * gamma) ** 2).mean(axis=1)


def curve(w: np.ndarray) -> np.ndarray:
    return np.stack([damage(w, t) for t in TS])


def stats(w: np.ndarray, t: float) -> tuple[float, float, float]:
    a = np.abs(w)
    r = a / a.mean(axis=1, keepdims=True)
    nz = r >= t
    z = 1.0 - nz.mean()
    x = np.log(np.maximum(r.ravel(), 1e-6))
    k = float(((x - x.mean()) ** 4).mean() / x.var() ** 2)
    return float(z), k, float(nz.any(axis=1).mean())


def weights(path: str = "ck.pt-090000.pt") -> dict[str, np.ndarray]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck)
    return {
        k: v.detach().float().numpy().reshape(v.shape[0], -1)
        for k, v in sd.items()
        if v.ndim == 2 and k.endswith("weight")
    }


def report(path: str = "ck.pt-090000.pt") -> list[dict]:
    out = []
    for name, w in weights(path).items():
        c = curve(w)
        mean = c.mean(axis=1)
        i = int(mean.argmin())
        z, k, frac = stats(w, 0.5)
        out.append(
            {
                "name": name,
                "shape": list(w.shape),
                "t_star": float(TS[i]),
                "mse_at_half": float(mean[np.argmin(np.abs(TS - 0.5))]),
                "mse_at_star": float(mean[i]),
                "zero_frac": z,
                "kurt_log": k,
                "rows_all_positive": frac,
            }
        )
    return out


def main() -> None:
    rows = report()
    rows.sort(key=lambda r: r["mse_at_half"] / r["mse_at_star"], reverse=True)
    print(f"{'matrix':28s} {'t*':>5s} {'zero':>6s} {'kurt':>6s} {'gain%':>6s}")
    for r in rows:
        gain = 100 * (1 - r["mse_at_star"] / r["mse_at_half"])
        print(f"{r['name']:28s} {r['t_star']:5.2f} {r['zero_frac']:6.3f} {r['kurt_log']:6.2f} {gain:6.2f}")
    ts = np.array([r["t_star"] for r in rows])
    zs = np.array([r["zero_frac"] for r in rows])
    ks = np.array([r["kurt_log"] for r in rows])
    gains = np.array([1 - r["mse_at_star"] / r["mse_at_half"] for r in rows])
    print(f"\n{len(rows)} matrices: t* mean {ts.mean():.3f} sd {ts.std(ddof=1):.3f} "
          f"range {ts.min():.2f}-{ts.max():.2f}")
    print(f"corr(t*, zero) {np.corrcoef(ts, zs)[0,1]:+.3f}  corr(t*, kurt) {np.corrcoef(ts, ks)[0,1]:+.3f}")
    print(f"MSE gain from t* vs 0.5: mean {100*gains.mean():.2f}% max {100*gains.max():.2f}%")
    with open("logs/thresh_law.json", "w", encoding="utf-8") as f:
        json.dump({"matrices": rows, "ts": ts.tolist()}, f, indent=1)


if __name__ == "__main__":
    main()
