"""The math testbed must compute the model's own function, or every variant it prices is fiction.

Pinned against `trainer.model.TinyLM` on identical weights in float64: if the forward here drifts from
the real one, this test fails before any arithmetic claim is believed.
"""

import numpy as np
import torch

from bench.mathlab import SHAPES, forward, init_params, run_case
from trainer.model import ModelCfg, TinyLM


def _load(p, model):
    sd = model.state_dict()
    sd["emb.weight"] = torch.tensor(p["emb"])
    sd["pos.weight"] = torch.tensor(p["pos"])
    sd["lnf.weight"] = torch.tensor(p["lnf"][0])
    sd["lnf.bias"] = torch.tensor(p["lnf"][1])
    for i, blk in enumerate(p["blocks"]):
        sd[f"blocks.{i}.ln1.weight"] = torch.tensor(blk["ln1"][0])
        sd[f"blocks.{i}.ln1.bias"] = torch.tensor(blk["ln1"][1])
        sd[f"blocks.{i}.ln2.weight"] = torch.tensor(blk["ln2"][0])
        sd[f"blocks.{i}.ln2.bias"] = torch.tensor(blk["ln2"][1])
        for name in ("qkv", "proj", "w1", "w2"):
            sd[f"blocks.{i}.{name}.weight"] = torch.tensor(blk[name])
    model.load_state_dict(sd)


def test_testbed_forward_matches_the_real_model_in_float64():
    p = init_params(seed=3)
    cfg = ModelCfg(**SHAPES, tied=True)
    model = TinyLM(cfg).double()
    _load(p, model)
    idx = np.random.default_rng(1).integers(0, SHAPES["vocab"], (2, SHAPES["ctx"]))
    with torch.no_grad():
        want = model(torch.from_numpy(idx)).numpy()
    got, _ = forward(p, idx)
    assert np.abs(got - want).max() < 1e-9, np.abs(got - want).max()


def test_a_constant_softmax_shift_is_exact_until_the_range_runs_out():
    p = init_params(seed=4)
    idx = np.random.default_rng(2).integers(0, SHAPES["vocab"], (1, SHAPES["ctx"]))
    ref, _ = forward(p, idx, softmax="max")
    static, _ = forward(p, idx, softmax="static")
    assert np.abs(static - ref).max() < 1e-12


def test_folding_a_norm_gain_into_the_next_weight_is_exact():
    r = run_case("fold")
    assert r["max|dlogit|"] < 1e-12, r["max|dlogit|"]


def test_a_power_of_two_activation_scale_costs_no_more_than_absmax():
    r = run_case("bfp")
    assert abs(r["dCE_pow2"] - r["dCE_absmax"]) < 0.005, r


def test_quantising_q_k_and_v_to_int8_is_cheap_in_loss():
    r = run_case("attnin8")
    for arm in ("qk8", "v8", "all8"):
        dce = float(r[arm].split()[0].split(":")[1])
        assert abs(dce) < 0.005, r


def test_random_feature_attention_gets_better_as_the_feature_argument_shrinks():
    """A feature map that never improves with a smaller argument is implemented wrong, not approximate."""
    r = run_case("favor")
    small = float(r["n2_0.16"].split()[0].split(":")[1])
    big = float(r["n2_16"].split()[0].split(":")[1])
    assert small < big / 10, r


def test_four_bit_activations_and_weights_are_nearly_free_at_a_fixed_point():
    a = run_case("act_bits")
    w = run_case("w_bits")
    assert abs(float(a["a4"].split()[0].split(":")[1])) < 0.01, a
    assert abs(float(w["w4"].split()[0].split(":")[1])) < 0.01, w


def test_group_scales_are_exact_on_ternary_masters():
    """Ternary codes times one row gamma are representable in two bits, so no group layout buys anything."""
    r = run_case("group_scale")
    for key, val in r.items():
        if key.startswith("b"):
            assert float(val.split()[0].split(":")[1]) < 1e-12, (key, val)


def test_a_bf16_residual_stream_is_free_in_loss():
    r = run_case("resid")
    assert abs(float(r["bf16"].split()[0].split(":")[1])) < 1e-3, r


def test_rotation_only_pays_when_a_channel_is_an_outlier():
    """Hadamard rotation redistributes channel magnitude; with no outliers there is nothing to redistribute."""
    r = run_case("rot_q")
    flat_plain = float(r["flat_b4"].split()[0].split(":")[1])
    flat_rot = float(r["flat_b4"].split()[1].split(":")[1])
    spike_plain = float(r["spike_b4"].split()[0].split(":")[1])
    spike_rot = float(r["spike_b4"].split()[1].split(":")[1])
    assert abs(flat_rot - flat_plain) < 0.05 * flat_plain, r
    assert spike_rot < 0.7 * spike_plain, r


def test_bf16_logits_and_an_int16_residual_cost_nothing():
    assert abs(float(run_case("ce_prec")["bf16"].split(":")[1])) < 1e-3
    r = run_case("fp8_resid")
    assert abs(float(r["resid16"].split(":")[1])) < 0.01, r
    assert abs(float(r["resid12"].split(":")[1])) < 0.01, r


def test_asymmetric_ternary_beats_the_symmetric_rule_at_the_same_bits():
    r = run_case("asym")
    sym = float(r["sym"].split(":")[1])
    asym = float(r["asym"].split(":")[1])
    assert asym > sym, r


def test_the_tanh_gelu_is_free_and_the_polynomial_exp_is_not():
    r = run_case("approx")
    assert abs(float(r["gelu_tanh"].split()[0].split(":")[1])) < 1e-5, r
    assert float(r["exp_poly"].split()[0].split(":")[1]) > 1e-3, r


def test_per_channel_scales_do_not_beat_per_token_scales():
    r = run_case("act_chan")
    tok = float(r["b8"].split()[0].split(":")[1])
    chan = float(r["b8"].split()[1].split(":")[1])
    assert abs(chan - tok) < 0.005, r


def test_the_artifact_loads_into_the_real_forward():
    """The real-weight cases are only worth their numbers if the testbed reproduces the shipped model."""
    from bench import mathlab as ml
    from trainer.configs import get
    from trainer.export import load_compressed

    keep = dict(SHAPES)
    try:
        ml.set_shapes(ml.REAL)
        p = ml.artifact_params()
        model = TinyLM(get("reference").model)
        load_compressed("model_ref_codes.npz", model)
        model.eval()
        idx = ml._real_tokens(seqs=1)[:, :8]
        with torch.no_grad():
            ref = model(torch.from_numpy(idx)).double().numpy()
        got, _ = forward(p, idx)  # exact erf here: 8 tokens are cheap, and this is the strong pin
        assert np.abs(got - ref).max() < 1e-4
        fast, _ = forward(p, idx, **ml._REAL_KW)  # the tanh shortcut the 512-token cases run on
        assert abs(np.abs(fast).mean() - np.abs(got).mean()) < 0.01
    finally:
        ml.set_shapes(keep)


def test_eight_bit_adam_state_needs_the_log_domain():
    """The 8-bit optimizer state died on uint8 of sqrt(v); a log2 encoder over the same 8 bits survives."""
    rows = run_case("adam8_log")
    assert rows["sqrt8_ratio"] > 1.02, rows
    assert rows["log8_ratio"] < 1.005, rows


def test_a_fitted_codebook_reconstructs_better_than_a_uniform_grid():
    """Why the codebook null is informative: it is the better L2 quantiser and still loses on the model.

    A per-row 16-level Lloyd codebook beats uniform absmax on reconstruction error, so the shipped
    grid is not left on the table by mistake. What it loses is the row maximum, which the linear
    readout cares about more than average error.
    """
    import numpy as np

    from bench.mathlab import _absmax_rows, _lloyd_rows

    rng = np.random.default_rng(3)
    w = np.concatenate([rng.normal(0, 1, (4, 240)), rng.normal(0, 0.05, (4, 16)), rng.normal(0, 6, (4, 8))], axis=1)
    q_cb, _ = _lloyd_rows(w, 16)
    q_un = _absmax_rows(w, 4)
    err_cb = ((w - q_cb) ** 2).sum(axis=1)
    err_un = ((w - q_un) ** 2).sum(axis=1)
    assert (err_cb <= err_un).all()
    assert np.abs(q_un).max(axis=1).min() > 0.5 * np.abs(w).max(axis=1).min()
