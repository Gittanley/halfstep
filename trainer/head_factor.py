"""trainer/head_factor.py -- three "vocabulary pages" as a two-level softmax.

The idea: instead of one flat 8192-way prediction, predict a PAGE (coarse class) and then
an OFFSET within that page. Tokens are t = page(t) * off_size + offset(t), an exact partition
with no token lost and no token duplicated.

The accounting is where this idea is usually overclaimed, so both variants are explicit:

  PER_PAGE=True   every page has its own offset matrix. Parameters equal the flat head.
                  Training NLL needs only the true page offset -> 43x fewer MACs.
                  A FULL distribution (what an arithmetic coder needs) needs every page
                  offset -> no saving at all, identical to flat.

  PER_PAGE=False  one shared offset matrix. Full distribution is also 43x cheaper, but
                  P(offset | page) is then identical for every page, so pages can differ
                  only in their prior. That is a real capacity restriction, not a free win.

So: per-page offsets buy training speed, shared offsets buy inference speed, and nothing
buys both. Which one a caller wants depends on whether it needs NLL (training) or the full
normalised distribution (coding, sampling under exact likelihoods).
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pages:
    vocab: int
    d_model: int
    n_pages: int
    per_page_offsets: bool = True

    def __post_init__(self):
        if self.vocab % self.n_pages:
            raise ValueError("vocab %d is not divisible by n_pages %d"
                             % (self.vocab, self.n_pages))

    @property
    def off_size(self):
        return self.vocab // self.n_pages

    def page_of(self, token):
        return token // self.off_size

    def offset_of(self, token):
        return token % self.off_size


def params(pg):
    page_tab = pg.n_pages * pg.d_model
    off_tab = (pg.n_pages if pg.per_page_offsets else 1) * pg.off_size * pg.d_model
    return {"page": page_tab, "offset": off_tab, "total": page_tab + off_tab}


def flat_params(vocab, d_model):
    return vocab * d_model


def macs(pg, need="nll"):
    """MACs per token to produce what `need` requires.

    "nll"  -> P(page) for all pages + P(offset|page) for the true page only.
    "full" -> the whole normalised distribution over all vocab tokens."""
    if need not in ("nll", "full"):
        raise ValueError("need must be nll or full")
    page = pg.n_pages * pg.d_model
    if need == "nll":
        off = pg.off_size * pg.d_model          # only the true page
    elif pg.per_page_offsets:
        off = pg.n_pages * pg.off_size * pg.d_model   # every page
    else:
        off = pg.off_size * pg.d_model          # shared table, computed once
    return page + off


def savings(pg, need="nll"):
    return flat_params(pg.vocab, pg.d_model) / macs(pg, need)


def level_logits(hidden, page_tab, off_tab):
    """Return (page_logits (n_pages,), off_logits (off_size,)) for one hidden vector.
    numpy float32; the CUDA kernel would keep these in registers."""
    h = np.asarray(hidden, dtype=np.float32).reshape(-1)
    p = np.asarray(page_tab, dtype=np.float32) @ h
    o = np.asarray(off_tab, dtype=np.float32) @ h
    return p, o


def full_logprobs(hidden, page_tab, off_tab, pg):
    """log P(token) for every token. Requires the shared-offset variant to be cheap;
    with per-page offsets this touches every page table, exactly like the flat head."""
    h = np.asarray(hidden, dtype=np.float32).reshape(-1)
    page = np.asarray(page_tab, dtype=np.float32) @ h
    page = page - page.max()
    log_page = page - np.log(np.exp(page).sum())
    if pg.per_page_offsets:
        off = np.asarray(off_tab, dtype=np.float32) @ h          # (n_pages, off_size)
        out = np.empty((pg.n_pages, pg.off_size), dtype=np.float32)
        for i in range(pg.n_pages):
            o = off[i] - off[i].max()
            out[i] = log_page[i] + o - np.log(np.exp(o).sum())
    else:
        o = np.asarray(off_tab, dtype=np.float32) @ h
        o = o - o.max()
        log_off = o - np.log(np.exp(o).sum())
        out = log_page[:, None] + log_off[None, :]
    return out.reshape(-1)
