"""The coder lemmas must keep proving: a proof module that stops proving is worse than none."""

from __future__ import annotations

import subprocess
import sys


def test_every_lemma_still_proves():
    r = subprocess.run([sys.executable, "-m", "proofs.range_coder"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    for lemma in ("L1  sub-interval never collapses: proved",
                  "L2  renorm doubles the range in 32-bit arithmetic: E1 proved, E2 proved, E3 proved",
                  "L3a exit range above QUARTER: proved",
                  "R   exhaustive round trip: proved by exhaustion over 120 streams"):
        assert lemma in r.stdout, "missing %r in:\n%s" % (lemma, r.stdout)
    assert "largest run" in r.stdout
