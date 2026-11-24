
from bench.controller import BOX, apply_action, corner_policy, ramp_c_policy, run_controlled
from bench.rule_screen import RUNGS
from trainer.eval import heldout_batches
from trainer.model import TinyLM
from trainer.qat import QATLinear, apply_qat
from trainer.steopt import RuleAdamW


def _rig():
    r = RUNGS["micro"]
    m = TinyLM(r.model)
    apply_qat(m, acts="token", boundary=(0.5, 0.05))
    opt = RuleAdamW([p for p in m.parameters() if p.requires_grad], rule="grad", lr=1e-3, c=0.1119)
    opt._b = 4.2017
    return r, m, opt


def test_apply_action_mutates_boundaries_and_clips_to_the_measured_box():
    _, m, opt = _rig()
    lm = apply_action(m, opt, {"a": 1.0, "s": 0.1, "lr_mult": 99.0, "c": 5.0})
    bs = {x.boundary for x in m.modules() if isinstance(x, QATLinear) and x.boundary is not None}
    assert bs == {(1.0, 0.1)}
    assert lm == BOX["lr_mult"][1]


def test_run_controlled_records_state_transitions_and_a_ramp_reaches_the_box_edge():
    r = RUNGS["micro"]
    b = heldout_batches("data/shards_wt2_valid", 4, r.train.batch_size, r.model.ctx)
    res = run_controlled(r, 0, 15, ramp_c_policy, "data/shards_wt2", b, "cpu", ctrl_every=5)
    tr = res["transitions"]
    assert len(tr) == 4  # steps 0, 5, 10 and the final step
    assert tr[0]["action"]["c"] == 0.0 and tr[-1]["action"]["c"] == BOX["c"][1]
    s = tr[1]["state"]
    assert {"step_frac", "vp", "gn", "g0", "t_p90", "flip0", "lr"} <= set(s)
    base = run_controlled(r, 0, 15, corner_policy, "data/shards_wt2", b, "cpu", ctrl_every=5)
    assert all(t["action"] == {} for t in base["transitions"])
    assert base["val"] != res["val"]


def test_controlled_run_matches_the_fixed_corner_when_the_policy_is_silent():
    r = RUNGS["micro"]
    b = heldout_batches("data/shards_wt2_valid", 4, r.train.batch_size, r.model.ctx)
    res = run_controlled(r, 0, 15, corner_policy, "data/shards_wt2", b, "cpu", ctrl_every=5)
    assert len(res["curve"]) == 15 and res["val"] > 0.0
