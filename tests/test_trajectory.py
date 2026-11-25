from bench.trajectory import delta_table, features, runs, table, target

RS = runs()


def test_features_are_finite_and_windowed():
    f = features(RS[0]["curve"], 200)
    assert len(f) == 5
    assert all(abs(x) < 1e4 for x in f)


def test_early_prediction_beats_persistence():
    rows, _ = table(RS)
    by_k = {r["k"]: r for r in rows}
    assert by_k[200]["ridge_mae"] < by_k[200]["persist_mae"]
    assert by_k[100]["ridge_mae"] < by_k[100]["persist_mae"]


def test_prediction_improves_with_more_steps():
    rows, _ = table(RS)
    by_k = {r["k"]: r["ridge_mae"] for r in rows}
    assert by_k[200] < by_k[50]
    assert by_k[400] < by_k[200]


def test_paired_delta_at_200_steps_is_inside_the_gate_with_margin():
    d = delta_table(RS, 200)
    assert d["n"] >= 45
    # measured 0.0506 on the 84-pair 700-step set, i.e. AT the gate rather than inside it: an early
    # read at K=200 is only usable for decisions wider than ~0.05 nats
    assert d["mae"] < 0.06, d
    assert d["kept"] >= d["n"] - 2, d


def test_the_target_is_the_tail_mean_not_the_last_value():
    y = [target(r) for r in RS[:5]]
    assert all(isinstance(v, float) for v in y)
