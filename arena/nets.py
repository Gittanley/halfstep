"""Ternary policy net: {-1,0,+1} weights with one fp32 scale per output row, plus fp32 edges.

The shape copies the shipped language model's rule (a ternary body, fp32 first/last layer) because the
point of the arena is that a bot's genome is the same kind of object as the model: codes and scales, so it
packs and mutates the way the model does. 128 -> 64 -> 64 -> 4 is 12,820 parameters, plus a straight
line from the enemy bearing to the head.
"""

from __future__ import annotations

import numpy as np

from arena import env

# the input width is the environment's observation width, read rather than repeated: a retina appended in
# env.py must not leave the net reading 128 of 227 floats and silently ignore the rest
IN, HID, OUT = env.OBS, 64, 4  # 4 actions: move_x, move_y, turn, shoot
SKIP = 4  # obs slots 0:4 = enemy bearing sin, cos, range, visible, wired straight into the head
# w1, g1, b1, w2, g2, b2, w3, ws, b3 (the shipped language model is a ternary body with fp32 edges too)
PARAMS = IN * HID + HID + HID + HID * HID + HID + HID + HID * OUT + OUT * SKIP + OUT
# camo is two fp32 genes, not weights: the (brightness, contrast) of the body's paint
KEYS = ("w1", "g1", "b1", "w2", "g2", "b2", "w3", "ws", "b3", "camo")
CAMO_JUMP = 0.1  # chance a mutation resamples the paint instead of nudging it (cliff payoff)


class Genome:
    """A policy. Arrays are mutable in place so mutation is one pass over the struct."""

    __slots__ = ("age", "b1", "b2", "b3", "camo", "g1", "g2", "tag", "w1", "w2", "w3", "ws")

    def __init__(self, rng: np.random.Generator | None = None, sparsity: float = 0.5):
        if rng is None:  # zero genome: only useful as the parent of a mutation
            self.w1, self.w2 = np.zeros((HID, IN), np.int8), np.zeros((HID, HID), np.int8)
            self.g1, self.g2 = np.zeros(HID, np.float32), np.zeros(HID, np.float32)
            self.b1, self.b2 = np.zeros(HID, np.float32), np.zeros(HID, np.float32)
            self.w3, self.b3 = np.zeros((OUT, HID), np.float32), np.zeros(OUT, np.float32)
            self.ws = np.zeros((OUT, SKIP), np.float32)
            self.camo = np.ones(2, np.float32)  # maximally mismatched: no camouflage until evolved
        else:
            self.w1 = rng.choice(np.array([-1, 0, 1], np.int8), (HID, IN), p=[sparsity / 2, 1 - sparsity, sparsity / 2])
            self.w2 = rng.choice(
                np.array([-1, 0, 1], np.int8), (HID, HID), p=[sparsity / 2, 1 - sparsity, sparsity / 2]
            )
            self.g1 = np.full(HID, np.float32(np.sqrt(2.0 / IN)), np.float32)
            self.g2 = np.full(HID, np.float32(np.sqrt(2.0 / HID)), np.float32)
            self.b1 = rng.normal(0, 0.01, HID).astype(np.float32)
            self.b2 = rng.normal(0, 0.01, HID).astype(np.float32)
            self.w3 = (rng.normal(0, 0.05, (OUT, HID))).astype(np.float32)
            self.b3 = np.zeros(OUT, np.float32)
            # a straight line from the bearing to the trigger: through a ternary body this map is coarse
            # enough that "turn toward the enemy and fire" is hard to reach, so the head reads it directly
            self.ws = np.zeros((OUT, SKIP), np.float32)
            # paint starts somewhere on the palette, so selection can walk it toward any surface
            self.camo = np.array([rng.uniform(0.15, 0.95), rng.uniform(0.05, 0.90)], np.float32)
        self.age = 0
        self.tag = ""

    # -- inference -----------------------------------------------------------------------------------
    def hidden(self, obs: np.ndarray) -> np.ndarray:
        """(IN,) -> (HID,) or (n, IN) -> (n, HID); float32 throughout, the ternary body is the only trick."""
        # parentheses matter: `g1 * obs @ w1.T` is `(g1 * obs) @ w1.T`, a (64,) * (2,128) broadcast error
        h1 = np.maximum(self.g1 * (np.asarray(obs, np.float32) @ self.w1.T.astype(np.float32)) + self.b1, 0.0)
        return np.maximum(self.g2 * (h1 @ self.w2.T.astype(np.float32)) + self.b2, 0.0)

    def act(self, obs: np.ndarray) -> np.ndarray:
        """(IN,) or (n, IN) -> (4,) or (n, 4): move_x, move_y, turn, shoot, each in [-1, 1]."""
        obs = np.asarray(obs, np.float32)
        o = self.hidden(obs) @ self.w3.T + obs[..., :SKIP] @ self.ws.T + self.b3
        out = np.empty((*o.shape[:-1], 4), np.float32)
        out[..., :3] = np.clip(o[..., :3], -1.0, 1.0)
        out[..., 3] = (o[..., 3] > 0.0).astype(np.float32)
        return out

    __call__ = act

    # -- genome operations ---------------------------------------------------------------------------
    def copy(self) -> Genome:
        g = Genome()
        for k in KEYS:
            setattr(g, k, getattr(self, k).copy())
        g.age = self.age
        g.tag = self.tag
        return g

    def mutate(self, rng: np.random.Generator, flips: float = 0.02, scale: float = 0.05) -> Genome:
        g = self.copy()
        for w in (g.w1, g.w2):
            m = rng.random(w.shape) < flips
            w[m] = rng.choice(np.array([-1, 0, 1], np.int8), int(m.sum()))
        for s in (g.g1, g.g2):
            np.add(s, (rng.normal(0, scale, s.shape) * s).astype(np.float32), out=s)
        for b in (g.b1, g.b2):
            np.add(b, rng.normal(0, scale, b.shape).astype(np.float32), out=b)
        g.w3 += rng.normal(0, scale * 4, g.w3.shape).astype(np.float32)
        g.ws += rng.normal(0, scale * 4, g.ws.shape).astype(np.float32)
        g.b3 += rng.normal(0, scale * 4, g.b3.shape).astype(np.float32)
        # camouflage is a cliff in mismatch (docs/ARENA.md measures 4/4 hits at 0.215 mismatch, 0/0 at
        # 0.03), so a local kernel cannot find it: a tenth of mutations resample the paint outright.
        if rng.random() < CAMO_JUMP:
            g.camo[:] = rng.uniform(0.0, 1.0, 2).astype(np.float32)
        else:
            g.camo += rng.normal(0, scale * 2, 2).astype(np.float32)
        # the float head is the only unbounded part: without a clip a long chain of mutations walks to inf
        # and the layer produces NaN, which then poisons its fitness and the archive cell it lands in
        np.clip(g.w3, -20.0, 20.0, out=g.w3)
        np.clip(g.ws, -20.0, 20.0, out=g.ws)
        np.clip(g.b3, -20.0, 20.0, out=g.b3)
        np.clip(g.camo, 0.0, 1.0, out=g.camo)
        for s in (g.g1, g.g2):
            np.clip(s, 0.01, 4.0, out=s)
        g.age = self.age + 1
        return g

    @staticmethod
    def crossover(a: Genome, b: Genome, rng: np.random.Generator) -> Genome:
        """Per-row swap: a row is a unit of function (one output channel), which is what a mixed child
        should inherit whole. Per-weight crossover destroys both parents' learned rows."""
        c = a.copy()
        for k in ("w1", "g1", "b1", "w2", "g2", "b2", "ws", "camo"):
            x, y = getattr(a, k), getattr(b, k)
            if x.ndim == 2:
                m = rng.random(x.shape[0]) < 0.5
                setattr(c, k, np.where(m[:, None], x, y).copy())
            else:
                m = rng.random(x.shape[0]) < 0.5
                setattr(c, k, np.where(m, x, y).copy())
        c.age = max(a.age, b.age) + 1
        return c

    def pack(self) -> np.ndarray:
        """Flat float32 vector for storage, so a fossil is one blob and not eight arrays."""
        return np.concatenate([getattr(self, k).ravel().astype(np.float32) for k in KEYS])

    @staticmethod
    def unpack(v: np.ndarray) -> Genome:
        g = Genome()
        want = sum(getattr(g, k).size for k in KEYS)
        if v.size != want:  # an old champion file is loud, never a half-read genome
            raise ValueError(f"genome is {v.size} floats, this build needs {want}")
        i = 0
        for k in KEYS:
            cur = getattr(g, k)
            n = cur.size
            setattr(g, k, v[i : i + n].reshape(cur.shape).astype(cur.dtype))
            i += n
        return g


class Pack:
    """Many genomes evaluated in one call: weights stack on a leading axis so a whole generation's forward
    pass is one matmul per layer instead of one per bot. This is the difference between ~0.1 s and ~5 s per
    generation, because the arena calls its policy 360 times a round."""

    __slots__ = ("b1", "b2", "b3", "g1", "g2", "n", "w1", "w2", "w3", "ws")

    def __init__(self, genomes: list[Genome]):
        self.n = len(genomes)
        self.w1 = np.stack([g.w1 for g in genomes]).astype(np.float32)
        self.g1 = np.stack([g.g1 for g in genomes])
        self.b1 = np.stack([g.b1 for g in genomes])
        self.w2 = np.stack([g.w2 for g in genomes]).astype(np.float32)
        self.g2 = np.stack([g.g2 for g in genomes])
        self.b2 = np.stack([g.b2 for g in genomes])
        self.w3 = np.stack([g.w3 for g in genomes])
        self.ws = np.stack([g.ws for g in genomes])
        self.b3 = np.stack([g.b3 for g in genomes])

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, np.float32)
        h1 = np.maximum(self.g1 * np.matmul(self.w1, obs[..., None])[..., 0] + self.b1, 0.0)
        h2 = np.maximum(self.g2 * np.matmul(self.w2, h1[..., None])[..., 0] + self.b2, 0.0)
        o = np.matmul(self.w3, h2[..., None])[..., 0] + np.matmul(self.ws, obs[:, :SKIP, None])[..., 0] + self.b3
        out = np.empty((obs.shape[0], 4), np.float32)
        out[:, :3] = np.clip(o[:, :3], -1.0, 1.0)
        out[:, 3] = (o[:, 3] > 0.0).astype(np.float32)
        return out
