import math

from bench.surrogate import control, load, predict, ridge_loo


def test_a_law_that_exists_is_recovered():
    """The control: a synthetic law must be found, or the pipeline is the limit."""
    mae, med, zero = control()
    assert mae < 0.02, (mae, med)
    assert mae < zero / 5


def test_real_deltas_have_no_metadata_law():
    """If this fails, new data has a law and the surrogate must be rebuilt."""
    deltas = [a["delta"] for a in load()]
    zero = sum(abs(d) for d in deltas) / len(deltas)
    mae, _ = ridge_loo()
    assert mae > zero, (mae, zero)


def test_an_unseen_knob_is_bounded_by_its_class():
    arm = {"knob": "never_run", "klass": "opt", "params": 4.7, "corpus": "wt2", "path": "int"}
    mu, unc, src = predict(arm, load())
    assert src == "class"
    assert unc > 0.1
    assert math.isfinite(mu)


def test_transfer_uncertainty_grows_with_parameter_distance():
    train = load()
    near = predict({"knob": "grad_rule", "klass": "opt", "params": 4.7, "corpus": "wt2", "path": "int"}, train)
    far = predict({"knob": "grad_rule", "klass": "opt", "params": 29.6, "corpus": "wt2", "path": "int"}, train)
    assert far[1] > near[1] * 3
