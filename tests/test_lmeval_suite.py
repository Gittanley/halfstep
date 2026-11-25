"""The harness wrapper must score a continuation exactly, or every benchmark number it prints is noise."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lm_eval")

import math  # noqa: E402

from bench.lmeval_suite import _lm_class  # noqa: E402
from trainer.configs import TINY  # noqa: E402
from trainer.export import save_compressed  # noqa: E402
from trainer.model import TinyLM  # noqa: E402

TOKENIZER = "data/tokenizer/ts8k.model"


@pytest.fixture(scope="module")
def adapter(tmp_path_factory):
    path = tmp_path_factory.mktemp("art") / "tiny.npz"
    torch.manual_seed(0)
    save_compressed(TinyLM(TINY.model), path)
    return _lm_class()(str(path), TOKENIZER, "cpu", cfg=TINY.model)


def test_a_continuation_scores_as_the_sum_of_its_tokens(adapter):
    ctx, cont = "Once upon a time", " there was a girl"
    (total, greedy), = adapter.loglikelihood([_req((ctx, cont))])
    assert total < 0.0
    # the same text scored as two halves must add up
    a, _ = adapter.loglikelihood([_req((ctx, cont[:6]))])[0]
    b, _ = adapter.loglikelihood([_req((ctx + cont[:6], cont[6:]))])[0]
    assert abs((a + b) - total) < 1e-4


def test_an_empty_continuation_scores_zero(adapter):
    assert adapter.loglikelihood([_req(("hello", ""))])[0] == (0.0, True)


def test_rolling_loglikelihood_is_negative_and_finite(adapter):
    lp = adapter.loglikelihood_rolling([_req(("The cat sat on the mat. " * 40,))])[0]
    assert lp < 0.0 and not math.isnan(lp)


def test_generate_until_returns_a_string_without_the_prompt(adapter):
    out, = adapter.generate_until([_req(("Once upon a time", {"max_gen_toks": 4}))])
    assert isinstance(out, str) and "Once upon a time" not in out


def _req(args):
    class _R:
        pass

    r = _R()
    r.args = args
    return r
