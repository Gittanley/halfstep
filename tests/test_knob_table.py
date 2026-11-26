from bench.knob_table import SCHEMA, parse_label, record, synth


def test_every_record_carries_every_knob_and_dim():
    r = record(rung="tiny", val=1.0, sec=2.0)
    assert tuple(r) == SCHEMA
    assert r["params"] > 0 and r["d"] > 0 and r["layers"] > 0
    assert r["inferred"] is False


def test_a_label_that_names_a_knob_is_parsed_and_flagged_inferred():
    b = parse_label("grad_bnd_a0.5")
    assert b["boundary"][0] == 0.5 and b["inferred"] is True
    assert parse_label("aug_c0.25")["grad_c"] == 0.25
    assert parse_label("ctrl")["rule"] == "adam"
    assert "boundary" not in parse_label("adam")


def test_the_inverse_pipeline_recovers_a_known_knob_optimum():
    # The pipeline's own positive control: a surrogate that cannot find this optimum cannot be
    # trusted on real arms, and the tree/surface split is the measured reason it works.
    r = synth(n=240, seed=0)
    assert r["pass"], r
    assert r["mae_surface"] < r["mae_tree"]
