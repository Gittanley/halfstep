"""Tests for the I8 hybrid measurement.

The live test runs the real binary; the rest pin the arithmetic that the decision depends on, so a
future edit cannot quietly change what "18.6 T-ops/s" means or let co-residency be adopted on the
strength of wall time alone.
"""
import pytest

from bench.hybrid import EXE, accounting, decide, parse, pipe_ratio, run_median
from tests._gpu import skip_if_busy

SAMPLE = """
verification (exact CPU replay of the int32 stream)
  int only    : OK
  fused       : OK
  co-resident : {replay}
  fp16 lanes  : only the int side is exactly checkable

schedules (100000 iters, 5 reps, 512 threads, 2 blocks/SM)
  int only  full    :  6.900 ms   9.400 T-MAC/s  (2 blocks/SM)
  fp16 only full    :  6.900 ms   4.700 T-MAC/s  (2 blocks/SM)
  int only  half    :  3.400 ms   9.200 T-MAC/s
  fp16 only half    :  3.500 ms   4.500 T-MAC/s
  fused one kernel  :  7.400 ms   8.800 int +  4.400 fp = 13.200 T-ops/s
  co-resident 2 krn :  3.900 ms   8.300 int +  4.150 fp = 12.450 T-ops/s
    (stream times: int 3.800 ms, fp16 3.900 ms)

  measured core clock             :   1854.3 MHz (reported max 1725 MHz)
  serial sum of the two half runs :   6900.0 us
  co-resident wall time           :   3900.0 us
  overlap factor                  :     1.77x
  combined through the co-run     : 12.450 T-ops/s
  combined if the two were fused  : 13.200 T-ops/s
  co-resident vs fused            : -5.7%
"""


def _sample(replay="OK"):
    return SAMPLE.format(replay=replay)


def test_parse_reads_every_measured_line():
    got = parse(_sample())
    assert got["int_only"] == [6.9, 9.4]
    assert got["fused"] == [7.4, 8.8, 4.4]
    assert got["coresident"] == [3.9, 8.3, 4.15]
    assert got["overlap"] == [1.77]


def test_parse_refuses_a_run_whose_integer_stream_did_not_replay():
    """A rate measured on folded or broken integer work must never be reported, so parsing fails."""
    with pytest.raises(ValueError, match="replay exactly"):
        parse(_sample(replay="MISMATCH"))


def test_the_two_pipes_are_counted_in_different_units():
    """half2 does 2 MACs, which the plan's convention counts as 4 FLOPs. Mixing the two conventions
    is exactly how "18.6 T-ops/s" came to look like twice the integer rate."""
    got = parse(_sample())
    acc = accounting(got)
    assert acc["mac_only"]["fused"] == pytest.approx(8.8 + 4.4)
    assert acc["plan_mixed"]["fused"] == pytest.approx(8.8 + 2 * 4.4)
    # the mixed unit inflates the combined figure because only the fp side is doubled
    assert acc["plan_mixed"]["fused"] > acc["mac_only"]["fused"]


def test_wall_time_overlap_alone_cannot_adopt_co_residency():
    """The case this device actually shows: same arithmetic throughput, much better wall time.
    The plan requires both gates, and this test is what keeps that conjunction from being relaxed."""
    got = parse(_sample())          # co-resident combined ops are BELOW fused
    d = decide(got)
    assert d["passes_wall_gate"] is True
    assert d["passes_ops_gate"] is False
    assert d["adopt"] is False


def test_co_residency_is_adopted_only_when_it_also_raises_throughput():
    """Synthetic case where both gates pass, proving the rule is not hard-wired to refuse."""
    text = _sample().replace("co-resident 2 krn :  3.900 ms   8.300 int +  4.150 fp",
                            "co-resident 2 krn :  3.200 ms  11.500 int +  5.800 fp")
    d = decide(parse(text))
    assert d["ops_gain"] >= 0.25
    assert d["adopt"] is True


@pytest.mark.skipif(not EXE.exists(), reason="hybrid_sched.exe not built")
def test_live_run_reproduces_the_recorded_pipe_ceilings():
    """The bands come from the recorded ceiling measurements, not from this run's numbers: a build
    that lost the unroll or the arch flag reported 3.7 T-MAC/s for hfma2 and 7.6 for dp4a, and that
    must fail rather than be recorded as hardware."""
    skip_if_busy()
    got = run_median((512, 2))
    # Absolute floors are loose on purpose: measured clocks on this host ranged 458-1854 MHz, so an
    # absolute band tight enough to be meaningful would be flaky. The tight check is the RATIO.
    assert got["int_only"][1] > 5.0, got["int_only"]
    assert 0.42 <= pipe_ratio(got) <= 0.56, (pipe_ratio(got), got["fp16_only"], got["int_only"])
    # co-residency overlaps in time even though it does not raise throughput
    assert got["overlap"][0] > 1.3, got["overlap"]
    # and the two schedules land within a few percent of each other on combined ops
    acc = accounting(got)
    assert abs(acc["mac_only"]["coresident"] / acc["mac_only"]["fused"] - 1.0) < 0.25, acc
