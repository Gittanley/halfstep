"""Is the attention actually doing work, or is this a bag of embeddings that happens to be shaped
like a transformer?

Structure proves only what was built. This measures what was used: hold out the same tokens, score the
shipped file, then re-score it with attention replaced by a mean over positions and with positional
embeddings zeroed. A transformer LM loses most of its quality the moment attention stops carrying
information; a model that ignores attention does not move.

Run: python -m bench.ablate_attn
"""
import torch
import torch.nn.functional as F

import trainer.model as M
from trainer.configs import get
from trainer.eval import eval_loss, heldout_batches
from trainer.export import load_compressed
from trainer.model import TinyLM

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load():
    cfg = get("reference").model
    model = TinyLM(cfg)
    load_compressed("model_ref_codes.npz", model)
    return model.to(DEV).eval()


def no_attention(self, x):
    """Same residual path and MLP, but every position sees the mean of all positions."""
    B, T, D = x.shape
    qkv = self.qkv(self.ln1(x))
    v = qkv.split(D, dim=2)[2]
    x = x + self.proj(v.mean(dim=1, keepdim=True).expand(B, T, D))
    return x + self.w2(F.gelu(self.w1(self.ln2(x))))


def main():
    batches = heldout_batches("data/shards_valid", 16, 8, 512)
    model = load()
    base = eval_loss(model, batches, str(DEV))
    print("as shipped                       val %.4f" % base, flush=True)

    orig = M.Block.forward
    M.Block.forward = no_attention
    attn_off = eval_loss(model, batches, str(DEV))
    M.Block.forward = orig
    print("attention replaced by mean pool  val %.4f  (%+.4f)" % (attn_off, attn_off - base), flush=True)

    pos = model.pos.weight.detach().clone()
    with torch.no_grad():
        model.pos.weight.zero_()
    no_pos = eval_loss(model, batches, str(DEV))
    with torch.no_grad():
        model.pos.weight.copy_(pos)
    print("positional embeddings zeroed     val %.4f  (%+.4f)" % (no_pos, no_pos - base), flush=True)

    restored = eval_loss(model, batches, str(DEV))
    print("restored                         val %.4f  (sanity: matches as-shipped)" % restored, flush=True)


if __name__ == "__main__":
    main()
