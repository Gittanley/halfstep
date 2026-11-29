"""The gain-versus-horizon reader: its two failure modes are a wrong evaluation grid and a silent empty read.

The reader is what decides whether a 700-step measurement is allowed to be called a recipe, so the parse has to
be pinned: the endpoint's val line carries the previous step number, which is exactly the kind of off-by-one
that would make every lever look like it decays.
"""
import pathlib

from bench import gain_decay


def _write(tmp_path, body):
    p = pathlib.Path(tmp_path) / "run.log"
    p.write_text(body, encoding="utf-8")
    return str(p)


LOG = """step     0  loss  9.1294  lr 3.00e-05
           val  9.0942  (held-out, 4 batches)
step   100  loss  6.0976  lr 1.48e-03
           val  6.0674  (held-out, 4 batches)
step   200  loss  5.4127  lr 1.33e-03
           val  5.6516  (held-out, 4 batches)
300 steps in 451.8 s -> 6346 tok/s (advisory: torch reference loop)
"""


def test_the_endpoint_val_is_filed_at_the_runs_own_step_count(tmp_path):
    rows = gain_decay.eval_points(_write(tmp_path, LOG))
    assert rows == [(0, 9.0942), (100, 6.0674), (300, 5.6516)]


def test_a_pair_with_no_points_is_reported_not_silently_skipped(tmp_path):
    empty = _write(tmp_path, "no evals here\n")
    rows = gain_decay.eval_points(empty)
    assert rows == []
    assert gain_decay.peak([(0, 0.5), (10, -0.2), (20, 0.1)]) == (10, -0.2)
    assert gain_decay.slope([(0, -1.0)]) != gain_decay.slope([(0, -1.0)])
