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
        return (torch.from_numpy(x).to(torch.long),
                torch.from_numpy(y).to(torch.long))

    def state(self):
        return {"kind": self.kind, "gen": self.gen.bit_generator.state}

    def set_state(self, state):
        self.gen.bit_generator.state = state["gen"]


def as_source(data, seed=0):
    """Accept a flat tensor, a Shards set, or an existing source."""
    if hasattr(data, "next_batch"):
        return data
    if isinstance(data, (torch.Tensor, np.ndarray)):
        return TensorSource(data, seed=seed)
    if hasattr(data, "shards") and hasattr(data, "batch"):
        return ShardSource(data, seed=seed)
    raise TypeError("cannot use %r as a batch source" % (type(data).__name__,))
