"""Tests for the tokens law: the fit must recover a planted saturation and its error bars must react."""



from bench.tokens_law import fit, loo, per_doubling


def test_a_planted_saturating_curve_is_recovered():
    rows = [(d, 0.5 + 3.0 * d**-0.4) for d in (10.0, 20.0, 40.0, 80.0, 160.0, 320.0)]
    b, a, c = fit(rows)
    assert abs(b - 0.4) < 0.02
    assert abs(a - 3.0) < 0.05
    assert abs(c - 0.5) < 0.01


def test_the_doubling_value_is_negative_and_shrinks_with_tokens():
    p = fit([(d, 0.5 + 3.0 * d**-0.4) for d in (10.0, 20.0, 40.0, 80.0, 160.0, 320.0)])
    v1, v2 = per_doubling(p, 100.0), per_doubling(p, 1_000.0)
    assert v1 < 0.0 and v2 < 0.0
    assert abs(v2) < abs(v1)


def test_leave_one_out_flags_a_point_that_leaves_the_law():
    rows = [(d, 0.5 + 3.0 * d ** -0.4) for d in (10.0, 20.0, 40.0, 80.0, 160.0)]
    rows.append((320.0, 1.9))  # far below the curve
    errs = {d: pr - y for d, y, pr in loo(rows)}
    assert max(errs, key=lambda d: abs(errs[d])) == 320.0
    assert abs(errs[320.0]) > 0.5
    # a 3-parameter law fitted to six points also shifts everywhere, which is the point of LOO here
    assert max(abs(e) for d, e in errs.items() if d < 320.0) > 0.05


def test_three_points_do_not_identify_the_law():
    three = fit([(98.0, 2.1353), (197.0, 2.0164), (393.0, 1.8728)])
    two = fit([(98.0, 2.1353), (197.0, 2.0164)])
    # dropping one of three points moves the asymptote by more than its own value: not identified
    assert abs(three[2] - two[2]) > abs(three[2])
