"""Tests for the retrieval probe in bench/eval_suite.py.

The probe used to slice its prompt to `ids[-200:]`. Past 200 tokens that cut the colour fact off the
front, so the row reported chance-level accuracy for a model that was never shown the fact. These pin
the guard: a distance whose prompt does not fit in the context is skipped, not truncated.
"""
import torch

from bench.eval_suite import retrieval_accuracy
from trainer.configs import get
from trainer.model import TinyLM


class StubTokenizer:
    """One id per whitespace word, ids below the model's vocabulary.

    The probe only calls encode(), so a real sentencepiece model is not needed and the test does not
    depend on data/ (which is not checked in)."""

    def __init__(self):
        self.ids = {}

    def encode(self, text, out_type=int):
        out = []
        for word in text.split():
            if word not in self.ids:
                self.ids[word] = len(self.ids) + 1
            out.append(self.ids[word])
        return out


def test_retrieval_skips_a_distance_that_would_cut_the_fact_off():
    torch.manual_seed(0)
    cfg = get("micro").model          # ctx 256: the prompt costs N + 13 tokens
    model = TinyLM(cfg).eval()
    sp = StubTokenizer()
    filler = ["word%d" % i for i in range(64)]

    out = retrieval_accuracy(model, sp, filler, "cpu", distances=(16, 128, 256), trials=2)

    assert 16 in out and 128 in out, "distances that fit must be measured: %r" % (sorted(out),)
    assert 256 not in out, "a prompt of 269 tokens does not fit ctx 256 and must be skipped"
    for n, acc in out.items():
        assert 0.0 <= acc <= 1.0, (n, acc)
