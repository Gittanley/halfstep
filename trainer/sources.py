"""trainer/sources.py -- batch sources, so the loop does not know where tokens live.

Two representations exist: a flat in-memory token tensor (tests, small slices) and sharded
memmaps (the real corpus). Both are behind one method, next_batch, and both are
checkpointable. The checkpoint part is not optional: a resumed run that silently re-seeds its
data order is not the same run, and the loss curve will not reproduce.

Each source owns its own RNG type (torch for tensors, numpy for shards), so a source is the
only place that has to know which generator a representation needs.
"""

import numpy as np
import torch


def sample_batch(tokens, batch_size, seq_len, gen):
    """Random contiguous crops, targets shifted by one. tokens is a flat int64 tensor."""
    n = tokens.numel()
    if n <= seq_len + 1:
        raise ValueError("need more than seq_len+1 tokens, got %d" % n)
    starts = torch.randint(0, n - seq_len - 1, (batch_size,), generator=gen)
    idx = starts[:, None] + torch.arange(seq_len)[None, :]
    return tokens[idx], tokens[idx + 1]


class TensorSource:
    """Random crops from one flat int64 token tensor."""

    kind = "tensor"

    def __init__(self, tokens, seed=0):
        if not isinstance(tokens, torch.Tensor):
            tokens = torch.as_tensor(tokens, dtype=torch.long)
        self.tokens = tokens
        self.gen = torch.Generator().manual_seed(seed)

    def next_batch(self, batch_size, seq_len):
        return sample_batch(self.tokens, batch_size, seq_len, self.gen)

    def state(self):
        return {"kind": self.kind, "gen": self.gen.get_state()}

    def set_state(self, state):
        self.gen.set_state(state["gen"])


class ShardSource:
    """Random crops from a trainer.data.Shards memory-mapped shard set."""

    kind = "shards"

    def __init__(self, shards, seed=0):
        self.shards = shards
        self.gen = np.random.default_rng(seed)

    def next_batch(self, batch_size, seq_len):
        x, y = self.shards.batch(batch_size, seq_len, self.gen)
        return (torch.from_numpy(x).to(torch.long), torch.from_numpy(y).to(torch.long))

    def state(self):
        return {"kind": self.kind, "gen": self.gen.bit_generator.state}

    def set_state(self, state):
        self.gen.bit_generator.state = state["gen"]


class EpochShardSource:
    """Every window of the corpus exactly once per epoch, in a shuffled order.

    ShardSource draws shard and offset independently, so two runs see different mixtures and an
    "epoch" has no definition -- which makes "epoch 1 vs epoch 2" unmeasurable. This walks each
    shard's windows in a shuffled order (order from the seed and the epoch index), so a comparison
    at matched tokens also has matched data. The tail shorter than seq_len is dropped.
    """

    kind = "epoch_shards"

    def __init__(self, shards, seed=0):
        self.shards = shards
        self.seed = seed
        self.epoch = 0
        self.cursor = 0
        self.plan = None
        self.plan_seq = None

    def _build(self, seq_len):
        rng = np.random.default_rng([self.seed, self.epoch])
        ids, offs = [], []
        for i in rng.permutation(len(self.shards.shards)):
            n_win = (len(self.shards.shards[i]) - 1) // seq_len
            if n_win <= 0:
                continue
            ids.append(np.full(n_win, i, dtype=np.int32))
            offs.append(np.arange(n_win, dtype=np.int64) * seq_len)
        if not ids:
            raise ValueError("no shard longer than seq_len+1")
        order = rng.permutation(sum(len(a) for a in ids))
        self.plan = (np.concatenate(ids)[order], np.concatenate(offs)[order])
        self.plan_seq = seq_len

    def next_batch(self, batch_size, seq_len):
        if self.plan is None or self.plan_seq != seq_len:
            self._build(seq_len)
        if self.cursor + batch_size > len(self.plan[1]):
            self.epoch += 1
            self.cursor = 0
            self._build(seq_len)
            print("data: epoch %d begins" % self.epoch)
        ids, offs = self.plan
        sel = slice(self.cursor, self.cursor + batch_size)
        self.cursor += batch_size
        x = np.empty((batch_size, seq_len), dtype=np.int64)
        y = np.empty((batch_size, seq_len), dtype=np.int64)
        for k in range(batch_size):
            data = self.shards.shards[ids[sel][k]]
            s = int(offs[sel][k])
            x[k] = data[s : s + seq_len]
            y[k] = data[s + 1 : s + seq_len + 1]
        return torch.from_numpy(x), torch.from_numpy(y)

    def state(self):
        return {
            "kind": self.kind,
            "seed": self.seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "plan_seq": self.plan_seq,
        }

    def set_state(self, state):
        self.seed = state["seed"]
        self.epoch = state["epoch"]
        self.cursor = state["cursor"]
        # the plan is rebuilt from (seed, epoch), so it is not stored
        self.plan, self.plan_seq = None, None
        if state.get("plan_seq"):
            self._build(state["plan_seq"])


class WorldSource:
    """One source split across ranks: rank 0 draws the global batch and broadcasts it.

    Broadcasting keeps the data order a single stream, so one checkpoint of the wrapped source
    resumes every rank at the same position; re-seeding each rank instead would give every rank its
    own sampler and make resume a different run.
    """

    kind = "world"

    def __init__(self, source, rank, world, device=None):
        if world < 2:
            raise ValueError("WorldSource needs world >= 2, got %d" % world)
        self.source = source
        self.rank = rank
        self.world = world
        self.device = device

    def next_batch(self, batch_size, seq_len):
        n = batch_size * self.world
        x, y = self.source.next_batch(n, seq_len) if self.rank == 0 else (None, None)
        return (self._share(x, n, seq_len), self._share(y, n, seq_len))

    def _share(self, t, n, seq_len):
        """Broadcast refills the buffer on every rank, so only rank 0 allocates from the source."""
        if self.rank == 0:
            buf = t.to(self.device) if self.device is not None else t
            buf = buf.to(torch.long).contiguous()
        else:
            buf = torch.empty(n, seq_len, dtype=torch.long, device=self.device)
        torch.distributed.broadcast(buf, src=0)
        lo = self.rank * (n // self.world)
        return buf[lo : lo + n // self.world]

    def state(self):
        return self.source.state()

    def set_state(self, state):
        self.source.set_state(state)


def as_source(data, seed=0):
    """Accept a flat tensor, a Shards set, or an existing source."""
    if hasattr(data, "next_batch"):
        return data
    if isinstance(data, (torch.Tensor, np.ndarray)):
        return TensorSource(data, seed=seed)
    if hasattr(data, "shards") and hasattr(data, "batch"):
        return ShardSource(data, seed=seed)
    raise TypeError("cannot use %r as a batch source" % (type(data).__name__,))
