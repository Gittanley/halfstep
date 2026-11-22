"""The system model must reproduce the stack's known numbers, or it is decoration.

The structure rows are computed by closed form here and compared against values published from
torch: a different code path, so a drift in either shows up as a diff. The loss rows are the four
real TinyStories anchors; three are solved on, so the gate is the fourth (the only prediction).
"""

import pytest

from bench import sysmodel as sm


@pytest.mark.parametrize(
    "got,said",
    [
        (sm.params(512, 8, 2048, 8192, 512), 29639680),
        (sm.params(512, 8, 2048, 8192, 512, uniq=4), 17048576),
        (sm.params(512, 8, 2048, 8192, 512, uniq=4, share_attn=True), 13902848),
        (sm.macs_fwd(512, 8, 2048, 8192, 512), 33554432),
        (sm.artifact_bytes(512, 8, 2048, 8192, 512), 10981312),
    ],
)
def test_structure_matches_the_published_numbers(got, said):
    assert got == said


def test_file_bytes_are_within_one_percent_of_the_shipped_npz():
    assert abs(sm.file_bytes(512, 8, 2048, 8192, 512) / 9289942 - 1) < 0.01


def test_every_anchor_is_reproduced_and_the_unfitted_one_predicts():
    e, b = sm.model()
    assert e * sm.NAT_PER_BPB == pytest.approx(0.4042, abs=0.002)  # the corpus floor, in BPB
    for _label, n, tokens, measured, _shared, batch in sm.ANCHORS:
        pred = sm.predict(e, b, n, tokens, batch=batch, base_batch=8)
        assert abs(pred - measured) < 0.02


def test_the_model_moves_the_way_the_stack_does():
    e, b = sm.model()
    base = sm.predict(e, b, 29639680, 385.25e6)
    assert sm.predict(e, b, 29639680, 2 * 385.25e6) < base  # more tokens is better
    assert sm.predict(e, b, 34000000, 385.25e6) < base  # more params is better
    assert sm.predict(e, b, 29639680, 385.25e6, batch=16) > base  # a wider batch costs quality
    assert sm.predict(e, b, 29639680, 385.25e6, swiglu=True) < base  # the measured swiglu lever
    assert abs(sm.NAT_PER_BPB - 0.3428) < 1e-3
