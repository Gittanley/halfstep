"""Turnkey job registry: one command per pending experiment, with its cost, gate and verdict.

Why this exists: every open item in `docs/superpowers/plans/` is a command line, a cost in minutes and
a numeric gate written in prose. That is enough for a careful reader and not enough for a tired one.
Here each item is a record, so the whole loop is `list` -> `run NAME` -> read one VERDICT block.

    python -m tools.jobs list                 # every job, its cost, its gate
    python -m tools.jobs doctor               # GPU, lock, disk, commit, test status
    python -m tools.jobs run t12.6-gqa        # refuses unless --dry (20 steps) or the cost is known
    python -m tools.jobs run t12.6-gqa --dry  # 20 steps per arm, 1 seed: does the path run at all
    python -m tools.jobs run t12.6-gqa --yes  # pay the quoted minutes

Rules encoded here, because they were learned by breaking them:
  * a real run prints its cost in minutes BEFORE it starts and needs --yes;
  * `--dry` is always available and always cheap, so a broken command is found in a minute,
  * two GPU jobs at once are refused (the file lock, `trainer/gpulock.py`);
  * a job that prints no parseable number says NO RESULT, never a made-up one;
  * the verdict is computed from the gate, so "it ran" and "it passed" cannot be confused.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import pathlib
import re
import subprocess
import sys
from collections.abc import Callable
from typing import Any

from tools import proc

LOG_DIR = pathlib.Path("logs")
RUNLOG = pathlib.Path("docs/RUNLOG.md")

# the treatment is the line's first token ("  grad_bnd0.5s0.05  steps-to-target ... | paired vs adam: ...")
PAIRED = re.compile(r"^\s*(\S+)\s+.*?paired vs (\S+): mean ([+-]?\d+\.\d+) sd (\d+\.\d+) se (\d+\.\d+)", re.M)
SEED_VAL = re.compile(r"seed\s+(\d+)\s+(\S+)\s+val\s+(\d+\.\d+)")
LOSS_LINE = re.compile(r"^\s+(\S+)\s+mean\s+(\d+\.\d+)", re.M)
PYTEST_SUM = re.compile(r"(\d+) passed|(\d+) failed")


@dataclasses.dataclass
class Job:
    """One experiment: the command, what it costs, and how to read its number."""

    name: str
    what: str
    stages: list[list[str]]
    tokens_per_seed: float = 0.0
    rate: float = 0.0
    arms: int = 1  # one process can train several arms; the cost is per arm
    gate: str = ""
    next_pass: str = ""
    next_fail: str = ""
    gpu: bool = True
    remote: bool = False  # a Kaggle push starts a real run; the CLI has no cancel, so never dry it
    dry_steps: int = 20
    dry_argv: list[str] = dataclasses.field(default_factory=list)
    block: Callable[[dict[str, Any]], tuple[str, bool]] | None = None

    def minutes(self, seeds: int) -> float:
        return 0.3 + self.tokens_per_seed * seeds * self.arms / max(self.rate, 1.0) / 60.0

    def cmd(self, seeds: int, steps: int | None, dry: bool) -> list[list[str]]:
        out = []
        for stage in self.stages:
            toks = list(stage)
            if not dry and steps is None:
                # no --steps given: keep the bench's own default instead of passing 0, which would run
                # zero steps and leave the gate reading a curve that never moved
                keep, skip = [], False
                for tok in toks:
                    if skip:
                        skip = False
                    elif tok == "--steps":
                        skip = True
                    else:
                        keep.append(tok)
                toks = keep
            row = []
            for tok in toks:
                if tok == "{seeds}":
                    row.append(str(min(seeds, 2)) if dry else str(seeds))
                elif tok == "{steps}":
                    row.append(str(steps if steps else (self.dry_steps if dry else 0)))
                else:
                    row.append(tok)
            if dry and self.dry_argv:
                row += self.dry_argv
            out.append(row)
        return out


def _pytest_gate(m: dict[str, Any]) -> tuple[str, bool]:
    if m["failed"]:
        return "%d test(s) failed" % m["failed"], False
    if not m["passed"]:
        return "NO RESULT (no pytest summary line)", False
    return "PASS: %d passed, 0 failed" % m["passed"], True


def _paired_gate(
    threshold: float, control: str, arm: str | None = None
) -> Callable[[dict[str, Any]], tuple[str, bool]]:
    """Promote when every gated arm is >= threshold nats better than `control`.

    `arm` names one treatment; without it every arm paired against `control` has to clear the bar together.
    Reading `rows[0]` gated on whichever arm printed first -- on a four-arm job that is the single `grad`
    rule, never the combination the job exists to test.
    """

    def decide(m: dict[str, Any]) -> tuple[str, bool]:
        rows = [p for p in m["paired"] if p[1] == control and (arm is None or p[0] == arm)]
        if not rows:
            return "NO RESULT (no 'paired vs %s' line%s in the log)" % (
                control,
                "" if arm is None else " for " + arm,
            ), False
        detail = ", ".join("%s %+.4f" % (p[0], float(p[2])) for p in rows)
        worst = max(float(p[2]) for p in rows)
        if worst <= -threshold:
            return "PASS: %s against a %.3f gate" % (detail, -threshold), True
        return "FAIL: %s against a %.3f gate" % (detail, -threshold), False

    return decide


def _horizon_gate(
    limit: float, control: str = "adam", arm: str | None = None
) -> Callable[[dict[str, Any]], tuple[str, bool]]:
    """Pass when the lever's benefit has VANISHED (the law's prediction), fail when it is still there.

    Every gated arm must have lost its benefit, so the decision reads the most negative delta, not the first.
    """

    def decide(m: dict[str, Any]) -> tuple[str, bool]:
        rows = [p for p in m["paired"] if p[1] == control and (arm is None or p[0] == arm)]
        if not rows:
            return "NO RESULT (no 'paired vs %s' line%s in the log)" % (
                control,
                "" if arm is None else " for " + arm,
            ), False
        detail = ", ".join("%s %+.4f" % (p[0], float(p[2])) for p in rows)
        worst = min(float(p[2]) for p in rows)
        if worst > -limit:
            return "PASS: %s, the benefit is gone -- the horizon law holds" % detail, True
        return "FAIL: %s, the lever still pays -- the horizon is further out" % detail, False

    return decide


JOBS: dict[str, Job] = {
    "t15.6a": Job(
        name="t15.6a",
        what="the width of the boundary bump: is s=0.25 a peak or a plateau on either side? (T15.6a) "
        "micro/wt2, 700 steps, 3 seeds, one paired control",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "bench.rule_screen",
                "--rung",
                "micro",
                "--rules",
                "adam",
                "--boundary",
                "0.5",
                "--boundary-s",
                "0.15",
                "0.25",
                "0.5",
                "--seeds",
                "{seeds}",
                "--steps",
                "{steps}",
                "--out",
                "logs/rule_boundary_s.json",
            ]
        ],
        tokens_per_seed=2.87e6,
        rate=40000.0,
        arms=4,
        gate="record the best width; take t15.6-ref at that width only if it beats s=0.25 by more than "
        "0.01 nats, otherwise 0.25 stands as the peak",
        next_pass="rerun t15.6-ref with --boundary-s set to the winning width (edit the job's stage)",
        next_fail="s=0.25 is a plateau or the peak; keep it and run t15.6-ref unchanged",
    ),
    "t15.6a2": Job(
        name="t15.6a2",
        what="narrow it further: the bump width was monotone down from 0.5 to 0.15, so s=0.05 and 0.10 "
        "against 0.15 as the anchor (T15.6a)",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "bench.rule_screen",
                "--rung",
                "micro",
                "--rules",
                "adam",
                "--boundary",
                "0.5",
                "--boundary-s",
                "0.05",
                "0.1",
                "0.15",
                "--seeds",
                "{seeds}",
                "--steps",
                "{steps}",
                "--out",
                "logs/rule_boundary_s2.json",
            ]
        ],
        tokens_per_seed=2.87e6,
        rate=40000.0,
        arms=4,
        gate="take the width with the best paired delta; a narrower width that is worse than 0.15 closes "
        "the sweep, and the reference run uses the best measured width",
        next_pass="set t15.6-ref --boundary-s to the best width and launch it",
        next_fail="0.15 stands; launch t15.6-ref at 0.15",
    ),
    "t15.6-ref": Job(
        name="t15.6-ref",
        what="the boundary STE surrogate and the grad rule, alone and combined (-28.9% steps at micro), "
        "at the rung that ships: wt2 reference, 3 epochs, 3 seeds, 4 arms (T15.6b/d)",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "bench.rule_screen",
                "--rung",
                "reference",
                "--rules",
                "adam",
                "grad",
                "--boundary",
                "0.5",
                "--boundary-s",
                "0.05",
                "--seeds",
                "{seeds}",
                "--steps",
                "{steps}",
                "--out",
                "logs/rule_boundary_ref.json",
            ]
        ],
        tokens_per_seed=8.2e6,
        rate=18400.0,
        arms=4,
        gate="promote the combination at <= -0.05 nats paired vs adam, and it must beat both single arms; "
        "a tie with grad alone retires the boundary surrogate at scale",
        next_pass="train the shipping candidate with the winning combination and confirm the artifact scores "
        "better on the 512-batch protocol before any export change",
        next_fail="record it, close T15.6 at the reference rung, keep flat STE",
        block=_paired_gate(0.05, "adam", arm="grad_bnd0.5s0.05"),
    ),
    "t14.3-horizon": Job(
        name="t14.3-horizon",
        what="the PySR gradient-augmented update rule over 3 epochs of wt2 micro: does -18% steps "
        "(700 steps, -0.0885 nats) survive saturation? (T14.3b)",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "bench.rule_screen",
                "--rung",
                "micro",
                "--rules",
                "adam",
                "grad",
                "--seeds",
                "{seeds}",
                "--steps",
                "{steps}",
                "--out",
                "logs/rule_horizon.json",
            ]
        ],
        arms=2,
        tokens_per_seed=6.3e6,
        rate=40000.0,
        gate="read the printed `paired val diff` for grad vs adam; promote at <= -0.05 nats (3 seeds, "
        "paired) and keep the steps-to-target column as the secondary read",
        next_pass="run t14.3-ref before crediting the rule at the shipping rung; record both tables",
        next_fail="record the number, close T14.3 as sub-gate, keep AdamW the default",
        block=_paired_gate(0.05, "adam", arm="grad"),
    ),
    "t14.3-ref": Job(
        name="t14.3-ref",
        what="the same rule at the rung that ships: wt2 reference, 3 epochs, 3 paired seeds; the only "
        "local test that can justify using it in a real run (T14.3c)",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "bench.rule_screen",
                "--rung",
                "reference",
                "--rules",
                "adam",
                "grad",
                "--seeds",
                "{seeds}",
                "--steps",
                "{steps}",
                "--out",
                "logs/rule_reference.json",
            ]
        ],
        arms=2,
        tokens_per_seed=8.2e6,
        rate=18400.0,
        gate="promote at <= -0.05 nats paired (the reference rung's gate is ~0.05); anything smaller is "
        "inside the schedule and is recorded as a null",
        next_pass="make it the default optimiser for new reference arms and record the transfer in docs/MEASURED.md",
        next_fail="record the number, close T14.3, AdamW stays the default",
        block=_paired_gate(0.05, "adam", arm="grad"),
    ),
    "lever-horizon": Job(
        name="lever-horizon",
        what="the falsifiable prediction of MATH 1.22: `gap = -0.3454 + 0.0295 ln s` says the boundary "
        "lever's benefit is gone by 1.2e5 steps, so a 120k-step micro run should show NO paired benefit",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "bench.rule_screen",
                "--rung",
                "micro",
                "--rules",
                "adam",
                "--boundary",
                "0.9315",
                "--boundary-s",
                "0.05",
                "--seeds",
                "{seeds}",
                "--steps",
                "{steps}",
                "--out",
                "logs/lever_horizon.json",
            ]
        ],
        arms=2,
        tokens_per_seed=4.92e8,
        rate=40500.0,
        gate="law holds if the paired diff is inside -0.03 nats (no benefit left, |gap| <= 0.02 at 120k); "
        "falsified if the benefit is still <= -0.05",
        next_pass="record it as the horizon confirming MATH 1.22, and stop selling the boundary lever as a "
        "capacity change in any long-run recipe",
        next_fail="refit the gap law with the long point and re-check the log form's slope; the speed-lever "
        "reading stands either way, only the horizon moves",
        gpu=True,
        remote=True,
        block=_horizon_gate(0.03, arm="adam_bnd0.9315s0.05"),
    ),
    "lever-horizon-60k": Job(
        name="lever-horizon-60k",
        what="MATH 1.22's prediction measured where this card can pay for it: at 60k steps the log law "
        "`-0.3454 + 0.0295 ln s` predicts the boundary benefit has shrunk to -0.02 nats, so a 60k-step "
        "TinyStories micro run should show NO paired benefit",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "bench.rule_screen",
                "--rung",
                "micro",
                "--rules",
                "adam",
                "--boundary",
                "0.9315",
                "--boundary-s",
                "0.05",
                "--train",
                "data/shards_full",
                "--val",
                "data/shards_valid",
                "--seeds",
                "{seeds}",
                "--steps",
                "{steps}",
                "--out",
                "logs/lever_horizon60k.json",
            ]
        ],
        arms=2,
        tokens_per_seed=2.46e8,
        rate=40500.0,
        gate="law holds if the paired diff is inside -0.03 nats at 60k steps (predicted -0.0205); "
        "falsified if the benefit is still <= -0.05",
        next_pass="record the horizon as confirmed on a second rung and re-state the recipe: the boundary "
        "belongs to short runs only",
        next_fail="SETTLED 2026-11-28: a slower decay than the 3,000-step window suggested is exactly what "
        "happened (-0.0988 nats at 60k steps), so this job no longer needs its 120k variant",
        block=_horizon_gate(0.03, arm="adam_bnd0.9315s0.05"),
    ),
    "qat-decide4k": Job(
        name="qat-decide4k",
        what="P12.6 second sub-step: the 2,000-step decide arm landed at 1.0315 nats, 0.0015 over the 1.03 keep "
        "line and 0.0517 over its fp16 source (0.9798). Four thousand more steps at the same 0.7e-3 ask whether "
        "that last 0.05 is a schedule artefact or the price of the ternary grid. Free, local GPU",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "trainer.train",
                "--rung",
                "small",
                "--shards",
                "data/shards_enwik8",
                "--eval-shards",
                "data/shards_enwik8_valid",
                "--steps",
                "{steps}",
                "--log-every",
                "400",
                "--eval-every",
                "500",
                "--eval-batches",
                "20",
                "--device",
                "cuda",
                "--ctx",
                "512",
                "--seq",
                "512",
                "--batch",
                "12",
                "--pos-enc",
                "alibi",
                "--warm-start",
                "_tmp/qat_decide.pt",
                "--qat",
                "acts",
                "--lr",
                "0.7e-3",
                "--save",
                "_tmp/qat_decide4k.pt",
            ]
        ],
        tokens_per_seed=4000 * 12 * 512,
        rate=15_000.0,
        gate="<= 1.03 nats crosses the keep line the 2,000-step arm missed by 0.0015; <= 1.00 would mean the "
        "grid costs nothing once the weights adapt",
        next_pass="the borrowed-base route is alive: price P12.5 SFT on SmolLM2-135M-Instruct next",
        next_fail="the last 0.05 nats is the ternary grid's price on this body; say so and size the from-scratch "
        "arm against it",
        dry_argv=["--steps", "20"],
    ),
    "fp-decide4k": Job(
        name="fp-decide4k",
        what="the matched fp control for `qat-decide4k`'s 1.0180: the same fp32 source (`_tmp/alibi30k.pt`), the "
        "same 0.7e-3 cosine stretched over 4,000 steps, the same logging, `--qat none`. `fp-decide2k` priced the "
        "grid at **+0.0560 nats** at 2,000 steps (`docs/MEASURED.md` `## 2026-12-04 14:5x`), so this run decides "
        "whether the price really falls with horizon or whether 1.0180 is just a better schedule. Free, local "
        "GPU, 22 min",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "trainer.train",
                "--rung",
                "small",
                "--shards",
                "data/shards_enwik8",
                "--eval-shards",
                "data/shards_enwik8_valid",
                "--steps",
                "{steps}",
                "--log-every",
                "400",
                "--eval-every",
                "500",
                "--eval-batches",
                "20",
                "--device",
                "cuda",
                "--ctx",
                "512",
                "--seq",
                "512",
                "--batch",
                "12",
                "--pos-enc",
                "alibi",
                "--warm-start",
                "_tmp/alibi30k.pt",
                "--qat",
                "none",
                "--lr",
                "0.7e-3",
                "--save",
                "_tmp/fp_decide4k.pt",
            ]
        ],
        tokens_per_seed=4000 * 12 * 512,
        rate=18_000.0,
        gate="X <= 0.99 means 1.0180 is the grid's price at 4,000 steps (+0.03 or more) and the price does NOT "
        "shrink with horizon; X >= 1.01 means the 4,000-step arm's read was the schedule after all",
        next_pass="quote the matched grid price at 4,000 steps next to the 2,000-step +0.0560 and stop calling "
        "the grid's price horizon-dependent until a third point says so",
        next_fail="the fp control also clears 1.01: the qat 4k arm's gain was the longer cosine, not the grid "
        "adapting; say so and drop the 'still descending' reading",
        dry_argv=["--steps", "20"],
    ),
    "fp-decide2k": Job(
        name="fp-decide2k",
        what="P12.6's paired control: the SAME fp32 source (_tmp/alibi30k.pt) continued 2,000 steps at the "
        "measured 0.7e-3 optimum with NO quantisation, so the gap to `qat-decide`'s 1.0315 separates the fresh "
        "schedule's price from the ternary grid's. Without it the +0.0517 against the 30,000-step 0.9798 is "
        "unattributed (`docs/MEASURED.md` `## 2026-12-04 14:1x`). Free, local GPU, 14 min",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "trainer.train",
                "--rung",
                "small",
                "--shards",
                "data/shards_enwik8",
                "--eval-shards",
                "data/shards_enwik8_valid",
                "--steps",
                "{steps}",
                "--log-every",
                "200",
                "--eval-every",
                "250",
                "--eval-batches",
                "20",
                "--device",
                "cuda",
                "--ctx",
                "512",
                "--seq",
                "512",
                "--batch",
                "12",
                "--pos-enc",
                "alibi",
                "--warm-start",
                "_tmp/alibi30k.pt",
                "--qat",
                "none",
                "--lr",
                "0.7e-3",
                "--save",
                "_tmp/fp_decide2k.pt",
            ]
        ],
        tokens_per_seed=2000 * 12 * 512,
        rate=15_000.0,
        gate="X >= 1.03 means the 2,000-step miss was the fresh schedule and the grid is free; X <= 0.99 means "
        "the grid costs at least 0.04 nats at this horizon and that is its price",
        next_pass="subtract X from 1.0315, quote that as the grid's price, then price P12.5 SFT",
        next_fail="the fp control also clears 1.03: the loss is the warm-start regime, not the grid; say so",
        dry_argv=["--steps", "20"],
    ),
    "qat-decide": Job(
        name="qat-decide",
        what="P12.6 first sub-step: ternarise _tmp/alibi30k.pt and keep training 2,000 steps at the measured "
        "4L/6L optimum lr 0.7e-3. Quantising a trained fp checkpoint with NO further training measured "
        "0.9467 -> 3.6820 nats (`docs/MEASURED.md` `## 2026-12-03`), so the borrowed-base route lives or dies "
        "on whether the weights adapt back. Free, local GPU, before any quota is spent",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "trainer.train",
                "--rung",
                "small",
                "--shards",
                "data/shards_enwik8",
                "--eval-shards",
                "data/shards_enwik8_valid",
                "--steps",
                "{steps}",
                "--log-every",
                "200",
                "--eval-every",
                "250",
                "--eval-batches",
                "20",
                "--device",
                "cuda",
                "--ctx",
                "512",
                "--seq",
                "512",
                "--batch",
                "12",
                "--pos-enc",
                "alibi",
                "--warm-start",
                "_tmp/alibi30k.pt",
                "--qat",
                "acts",
                "--lr",
                "0.7e-3",
                "--save",
                "_tmp/qat_decide.pt",
            ]
        ],
        tokens_per_seed=2000 * 12 * 512,
        rate=15_000.0,
        gate="<= 1.03 nats on the held-out shards keeps the borrowed-base route alive; > 1.15 kills "
        "P12.5/P12.6 and they fall back to the from-scratch 13-30M arm",
        next_pass="price P12.5: tool-grammar SFT on SmolLM2-135M-Instruct, then this same ternarise-and-continue "
        "on the flagship body",
        next_fail="write the shortfall next to the 3.6820 row and move P12.5/P12.6 to the from-scratch arm",
        dry_argv=["--steps", "20"],
    ),
    "emb4-8k": Job(
        name="emb4-8k",
        what="P12.6 at the horizon that matters: the tied embedding trained through its shipped 4-bit grid, "
        "8,000 steps against a matched control at the measured 0.7e-3 optimum. At 2,000 steps the grid was "
        "worth +0.0034 nats, inside the noise (`docs/MEASURED.md` `## 2026-12-04 23:0x`), but the record #3 "
        "artifact is 49 KB of 1.75 MB smaller at 256 tokens and ~14 MB of ~28 MB at a 49,152-token vocabulary, "
        "so whether the price stays inside the noise decides the shipped embedding width. The 30,000-step "
        "control on file (0.9798) ran at the rung default 2.0e-3, so it cannot price a 0.7e-3 arm; this job "
        "measures both sides instead. Free, local GPU, about 97 min",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "trainer.train",
                "--rung",
                "small",
                "--shards",
                "data/shards_enwik8",
                "--eval-shards",
                "data/shards_enwik8_valid",
                "--steps",
                "{steps}",
                "--log-every",
                "1000",
                "--eval-every",
                "1000",
                "--eval-batches",
                "20",
                "--device",
                "cuda",
                "--ctx",
                "512",
                "--seq",
                "512",
                "--batch",
                "12",
                "--pos-enc",
                "alibi",
                "--qat",
                "acts",
                "--lr",
                "0.7e-3",
                "--save",
                "_tmp/emb4_8k_ctrl.pt",
            ],
            [
                "python",
                "-u",
                "-m",
                "trainer.train",
                "--rung",
                "small",
                "--shards",
                "data/shards_enwik8",
                "--eval-shards",
                "data/shards_enwik8_valid",
                "--steps",
                "{steps}",
                "--log-every",
                "1000",
                "--eval-every",
                "1000",
                "--eval-batches",
                "20",
                "--device",
                "cuda",
                "--ctx",
                "512",
                "--seq",
                "512",
                "--batch",
                "12",
                "--pos-enc",
                "alibi",
                "--qat",
                "acts",
                "--qat-emb4",
                "--lr",
                "0.7e-3",
                "--save",
                "_tmp/emb4_8k_arm.pt",
            ],
        ],
        tokens_per_seed=2 * 8000 * 12 * 512,
        rate=17_000.0,
        gate="X = arm - control at 8,000 steps: X <= 0.01 keeps the 4-bit tied embedding in the shipped format, "
        "X >= 0.03 means the price grows with horizon and the embedding stays fp16",
        next_pass="ternarise the shipped artifact end to end with the 4-bit embedding and re-export, then re-run "
        "the native codec records on the smaller blob",
        next_fail="record the 8,000-step price next to the 2,000-step +0.0034 and keep the fp16 embedding",
        dry_argv=["--steps", "20"],
    ),
    "muon-time": Job(
        name="muon-time",
        what="the one Muon arm that never produced a number: equal WALL CLOCK at the small rung (lr 0.02, "
        "1332 steps), against adamw. Micro-rung Muon converted a 0.13-nat deficit into a 0.0045-nat tie by "
        "batching NS and sparing the embedding; whether that tie survives a rung where the step is 4.6x "
        "longer is unmeasured (`logs/muon_time.log` is a header line)",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "bench.method_screen",
                "--rung",
                "small",
                "--arms",
                "base",
                "muon_time",
                "--seeds",
                "{seeds}",
                "--train",
                "data/shards_wt2",
                "--val",
                "data/shards_wt2_valid",
            ]
        ],
        arms=2,
        tokens_per_seed=8.18e6,
        rate=17700.0,
        gate="Muon carries the micro-rung tie to the small rung if the paired diff is >= -0.03 nats; "
        "it is a small-rung loss if the diff is <= +0.05",
        next_pass="keep Muon out of the shipped recipe and say the tie is a micro-rung fact",
        next_fail="price the fused transformer step, which is the only thing that can pay for NS's arithmetic "
        "at a rung where the step is longer",
    ),
    "f135-tok": Job(
        name="f135-tok",
        what="the flagship body at 97.6M on 2xT4: tok/s and peak VRAM, the number the borrowed-base route "
        "quotes (P12.12). Registered 2026-12-04 while the weekly GPU quota was spent; the kernel is already "
        "pushed, so this is one session",
        stages=[
            [
                "python",
                "-m",
                "tools.kaggle_drive",
                "push",
                "--rung",
                "smol135",
                "--steps",
                "400",
                "--gpus",
                "2",
                "--amp",
                "--log-every",
                "50",
                "--export",
                "none",
                "--save-every",
                "2000",
            ]
        ],
        tokens_per_seed=400 * 8 * 512,  # 400 steps: 60 was inside warmup and could not separate steady state
        rate=20_000.0,
        gate="record tok/s and peak VRAM at 97,615,872 params; the arm counts as measured only if it beats "
        "18,000 tok/s on 2xT4 (the 29.6M rung's 67,742 scaled by 29.6/97.6) and peak VRAM stays under "
        "15,000 MiB; below that, quote the number you got and say the flagship does not fit the free clock",
        next_pass="quote it in docs/NUMBERS.md and web/numbers.html as the flagship's throughput; the browser "
        "build still waits on P12.7 rope + grouped K/V",
        next_fail="write the shortfall next to the 29.6M row in docs/MEASURED.md and price the rental again",
        remote=True,
    ),
    "t12.6-gqa": Job(
        name="t12.6-gqa",
        what="GQA n_kv=2 at reference scale: is -12.5% parameters free? (T12.6)",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "bench.method_screen",
                "--rung",
                "reference",
                "--arms",
                "int_15m",
                "gqa2_15m",
                "--seeds",
                "{seeds}",
                "--steps",
                "{steps}",
            ]
        ],
        tokens_per_seed=15e6,
        rate=15385.0,
        gate="promote at >= 0.02 nats paired better than int_15m",
        next_pass="re-export with save_compressed and score it on the 512-batch protocol, then update "
        "docs/MEASURED.md and the plan",
        next_fail="record the number in the plan, close T12.6, leave the flag off",
        block=_paired_gate(0.02, "int_15m"),
    ),
    "t12.6-gqa4": Job(
        name="t12.6-gqa4",
        what="GQA n_kv=4 at reference scale, same question at a smaller saving",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "bench.method_screen",
                "--rung",
                "reference",
                "--arms",
                "int_15m",
                "gqa4_15m",
                "--seeds",
                "{seeds}",
                "--steps",
                "{steps}",
            ]
        ],
        tokens_per_seed=15e6,
        rate=15385.0,
        gate="promote at >= 0.02 nats paired better than int_15m",
        next_pass="same export step as t12.6-gqa",
        next_fail="close the arm",
        block=_paired_gate(0.02, "int_15m"),
    ),
    "f1-variance": Job(
        name="f1-variance",
        what="F1: does the wide model's +0.18 penalty fall at 8.2M tokens? (T8.1)",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "bench.capacity_screen",
                "--rungs",
                "reference",
                "--wide",
                "--tokens",
                "8.2e6",
                "--seeds",
                "{seeds}",
            ]
        ],
        tokens_per_seed=16.4e6,
        rate=15400.0,
        dry_argv=["--tokens", "2e5"],
        gate="the wide arm's paired penalty should fall from +0.18 to <= +0.05",
        next_pass="the variance term comes back into bench/scaling.py and every ceiling projection is rebuilt with it",
        next_fail="retire the variance term in writing; the compute-only law stands",
    ),
    "f2b-3pass": Job(
        name="f2b-3pass",
        what="F2b: three passes over one 12M stream (T8.4). Answer on file: 2.0128, compute law holds",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "bench.repeat_probe",
                "--steps-per-pass",
                "2929",
                "--passes",
                "3",
                "--seeds",
                "{seeds}",
            ]
        ],
        tokens_per_seed=36e6,
        rate=13040.0,
        dry_argv=["--steps-per-pass", "20", "--passes", "1"],
        gate="compute law holds if the 3-pass val is < 2.10; overfitting if >= 2.13",
        next_pass="epoch 2 on Kaggle over the shipped shards is a real gain",
        next_fail="the repetition term returns to bench/scaling.py and the Kaggle epoch-2 plan is cut",
        dry_steps=200,
    ),
    "t8.5-memorise": Job(
        name="t8.5-memorise",
        what="T8.5: is a 3-pass model more memorising than a 1-pass model? (needs the harness first)",
        stages=[["python", "-u", "-m", "bench.memorisation"]],
        tokens_per_seed=0.0,
        rate=1.0,
        gate="caveat stays open unless 3-pass overlap beats 1-pass by more than its binomial s.e.",
        next_pass="label the epoch-2 artifact higher-recall wherever it is reported",
        next_fail="close the caveat in writing",
    ),
    "ship-emb4": Job(
        name="ship-emb4",
        what="T10.1 / C1: train the embedding at the 4-bit width it ships at (this changes the artifact)",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "trainer.train",
                "--rung",
                "reference",
                "--int",
                "--act-ckpt",
                "--qat",
                "acts",
                "--qat-emb4",
                "--shards",
                "data/shards_full",
                "--steps",
                "94000",
                "--save",
                "ck_emb4.pt",
            ],
            ["python", "-u", "-m", "bench.artifact_metrics", "model_ref_codes_q4qat.npz", "--batches", "512"],
        ],
        tokens_per_seed=385.25e6,
        rate=15400.0,
        gate="paired delta vs 1.5042 must be <= 0.005 nats for the 6.82 MiB file to ship",
        next_pass="ship model_ref_codes_q4qat.npz, archive the 7.45 MiB file, update every doc row",
        next_fail="the mask comes back; the file stays 7.45 MiB",
        dry_steps=20,
    ),
    "ship-combo": Job(
        name="ship-combo",
        what="C3: the combo retrain (layers 4, depth 8, share_attn). The only run that changes what ships",
        stages=[
            [
                "python",
                "-u",
                "-m",
                "trainer.train",
                "--rung",
                "reference",
                "--layers",
                "4",
                "--depth",
                "8",
                "--share-attn",
                "--int",
                "--act-ckpt",
                "--qat",
                "acts",
                "--shards",
                "data/shards_full",
                "--steps",
                "94000",
                "--save",
                "ck_combo.pt",
            ]
        ],
        tokens_per_seed=385.25e6,
        rate=16900.0,
        gate="measured reference penalty is +0.0191 nats at -42.5% params; ship if this seed lands within 0.01 of that",
        next_pass="save_compressed(emb_bits=8) -> 5.83 MiB, score it on the 512-batch protocol, ship",
        next_fail="the depth-sharing table is wrong; do not ship, re-measure at 3 seeds",
        dry_steps=20,
    ),
    "kaggle-ship-combo": Job(
        name="kaggle-ship-combo",
        what="the same check as ship-combo on 2x T4: 47,000 steps at global batch 16, about 3.1 h of the 30 GPU-h week",
        stages=[
            ["python", "-u", "-m", "tools.kaggle_drive", "upload", "--code-only"],
            [
                "python",
                "-u",
                "-m",
                "tools.kaggle_drive",
                "push",
                "--rung",
                "reference",
                "--layers",
                "4",
                "--depth",
                "8",
                "--share-attn",
                "--int",
                "--gpus",
                "2",
                "--batch",
                "8",
                "--act-ckpt",
                "--qat",
                "acts",
                "--steps",
                "47000",
            ],
        ],
        tokens_per_seed=385.25e6,
        rate=120000.0,
        gpu=False,
        remote=True,
        gate=(
            "the kernel log's final val must land within 0.01 of the local +0.0191 penalty; "
            "then fetch the export and score it on the 512-batch protocol"
        ),
        next_pass="save_compressed(emb_bits=8) -> 5.83 MiB from the fetched checkpoint; score 512 batches; ship",
        next_fail="the depth-sharing table is wrong; do not ship, re-measure at 3 seeds",
        dry_steps=200,
    ),
    "kaggle-ship-emb4": Job(
        name="kaggle-ship-emb4",
        what="C1/T10.1: the same model trained through its 4-bit embedding grid, 47,000 steps on 2x T4, about 3.1 h",
        stages=[
            ["python", "-u", "-m", "tools.kaggle_drive", "upload", "--code-only"],
            [
                "python",
                "-u",
                "-m",
                "tools.kaggle_drive",
                "push",
                "--rung",
                "reference",
                "--qat-emb4",
                "--int",
                "--gpus",
                "2",
                "--batch",
                "8",
                "--act-ckpt",
                "--qat",
                "acts",
                "--steps",
                "47000",
            ],
        ],
        tokens_per_seed=385.25e6,
        rate=120000.0,
        gpu=False,
        remote=True,
        gate="the fetched artifact must land within 0.005 nats of 1.5042 on the 512-batch protocol",
        next_pass="save_compressed(emb_bits=4) -> 6.82 MiB with no mask; ship it",
        next_fail="keep the mix30 mask and the 7.45 MiB file; record the null in the Tier 10 ledger",
        dry_steps=200,
    ),
    "kaggle-retrain-levers": Job(
        name="kaggle-retrain-levers",
        what=(
            "the one run that changes what ships: reference rung, one epoch (47,000 steps at global "
            "batch 16 = 385M tokens), with both measured levers on - the searched gradient rule and "
            "the ternary code boundary at a=0.5 s=0.05. 2x T4, about 3.1 h wall / 6.2 of the 30 W GPU-h. "
            "A CLI push starts the kernel, so launch it yourself from the Kaggle UI or accept the queue."
        ),
        stages=[
            ["python", "-u", "-m", "tools.kaggle_drive", "upload", "--code-only"],
            [
                "python",
                "-u",
                "-m",
                "tools.kaggle_drive",
                "push",
                "--rung",
                "reference",
                "--int",
                "--gpus",
                "2",
                "--batch",
                "8",
                "--act-ckpt",
                "--qat",
                "acts",
                "--opt",
                "rule_grad",
                "--boundary",
                "0.5",
                "0.05",
                "--steps",
                "47000",
            ],
        ],
        tokens_per_seed=385.25e6,
        rate=120000.0,
        gpu=False,
        remote=True,
        gate=(
            "the fetched checkpoint scored on the 512-batch protocol must beat the shipped 1.5050 by "
            "more than the 0.0053 se; the training log's own val is not the score"
        ),
        next_pass=(
            "python -m bench.fisher_quant --ckpt <fetched ckpt> --write model_ref_codes.npz "
            "--write-top 0.30 --rank fisher --batches 512  (mixed table + mask in one command), then "
            "python -u -m bench.score model_ref_codes.npz --batches 512 and ship if it beats 1.5050"
        ),
        next_fail=(
            "the levers attenuate below the gate at full horizon: record the attenuation, keep the "
            "shipped artifact, and quote the measured screen gain as a 5-12M-token result only"
        ),
        dry_steps=200,
    ),
    "verify": Job(
        name="verify",
        what="the whole check: ruff plus the fast test subset",
        stages=[
            ["ruff", "check", "."],
            [
                "python",
                "-m",
                "pytest",
                "tests",
                "-q",
                "-k",
                "not bit_exact and not no_register_spill and not chunked_tokenisation and not reproduces_the_recorded",
                "--deselect",
                "tests/test_ddp.py",  # Avast hijacks the hostname; gloo cannot bind
            ],
        ],
        gpu=False,
        gate="ruff reports no findings and no test fails (test_ddp is deselected: Avast DNS hijack)",
        block=_pytest_gate,
        next_pass="commit",
        next_fail="fix the failure before launching anything that costs GPU time",
    ),
}


def _cuda() -> bool:
    import torch  # noqa: PLC0415  (doctor must run even where torch is broken)

    return torch.cuda.is_available()


def _cuda_name() -> str:
    import torch  # noqa: PLC0415

    return torch.cuda.get_device_name(0)


def _lock_state() -> str:
    """Try to take the real lock (a stale file is not a held lock) and give it straight back."""
    from trainer import gpulock  # noqa: PLC0415

    try:
        gpulock.hold()
    except SystemExit:
        return "HELD (another job owns it; check 'nvidia-smi')"
    return "free"


def _size(path: pathlib.Path) -> int:
    if path.is_dir():
        return sum(f.stat().st_size for f in path.glob("*.bin"))
    return path.stat().st_size if path.exists() else 0


def _mem() -> tuple[int, int]:
    import torch  # noqa: PLC0415

    return torch.cuda.mem_get_info()


def _stamp() -> str:
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


def _parse(text: str) -> dict[str, Any]:
    return {
        "paired": PAIRED.findall(text),
        "seed_val": SEED_VAL.findall(text),
        "means": LOSS_LINE.findall(text),
        "failed": sum(int(f) for _p, f in PYTEST_SUM.findall(text) if f),
        "passed": sum(int(p) for p, _f in PYTEST_SUM.findall(text) if p),
    }


def _summary(text: str, m: dict[str, Any]) -> str:
    lines = []
    for arm, mean in m["means"]:
        lines.append("  %-10s mean %s" % (arm, mean))
    for arm, control, mean, sd, se in m["paired"]:
        lines.append("  %-16s paired vs %-10s %+.4f  (sd %s, se %s)" % (arm, control, float(mean), sd, se))
    if not lines:
        last = [ln for ln in text.splitlines() if ln.strip()][-6:]
        lines = ["  no numeric summary parsed; last lines:"] + ["    " + ln for ln in last]
    return "\n".join(lines)


def cmd_list() -> int:
    print("%-14s %8s  %s" % ("JOB", "MINUTES", "WHAT"))
    for job in JOBS.values():
        print("%-14s %8.1f  %s" % (job.name, job.minutes(3), job.what))
    print("\nminutes are for 3 seeds unless the job takes none. `run NAME --dry` is always 20 steps.")
    return 0


def cmd_doctor() -> int:
    ok = _cuda()
    print("cuda            %s" % (_cuda_name() if ok else "NO"))
    if ok:
        free, total = _mem()
        print("vram free       %.0f of %.0f MiB" % (free / 2**20, total / 2**20))
    print("gpu lock        %s" % _lock_state())
    try:
        head = proc.run(["git", "log", "--oneline", "-1"], capture_output=True, text=True, check=False).stdout.strip()
        dirty = proc.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=False).stdout.strip()
        print("git             %s%s" % (head, "  (dirty)" if dirty else ""))
    except OSError:
        print("git             unavailable")
    for name in ("data/shards_full", "data/shards_valid", "ck2.pt", "model_ref_codes.npz"):
        size = _size(pathlib.Path(name))
        print("%-20s %s" % (name, "%.1f MB" % (size / 1e6) if size else "MISSING"))
    rows = [
        ln
        for ln in (RUNLOG.read_text(encoding="utf-8").splitlines() if RUNLOG.exists() else [])
        if ln.startswith("| 2")
    ]
    print("last run        %s" % (rows[-1] if rows else "none recorded"))
    from tools.bench_lint import main as _lint  # noqa: PLC0415  (keeps doctor dependency-free)

    lint_rc = _lint(["--strict"])  # prints its own findings
    print("lint            %s" % ("clean" if lint_rc == 0 else "FINDINGS above: fix before paying for GPU time"))
    print("\nfirst move on any failure: read docs/RUNBOOK.md, then the log in logs/.")
    return lint_rc


def cmd_run(name: str, seeds: int, steps: int | None, dry: bool, yes: bool) -> int:  # noqa: PLR0911, PLR0912, PLR0915
    job = JOBS[name]
    minutes = 1.0 if dry else job.minutes(seeds)
    print(
        "job      %s\nwhat     %s\ncost     %.1f min%s"
        % (name, job.what, minutes, " (dry: 20 steps, 1 seed)" if dry else "")
    )
    for stage in job.cmd(seeds, steps, dry):
        print("stage    %s" % " ".join(stage))
    if dry:
        from tools.sched import estimate_minutes  # noqa: PLC0415  (a dry run must be priced like a queued one)

        est = [estimate_minutes(stage, seeds) for stage in job.cmd(seeds, steps, True)]
        if any(e is None for e in est) or sum(e for e in est if e) > 3.0:
            print(
                "\ndry refused: this job's `dry` form is the full command (%.1f min, no --steps to shrink). "
                "Run 20 steps by hand, or add --steps {steps} to the stage." % job.minutes(seeds)
            )
            return 3
    if dry and job.remote:
        print(
            "\ndry refused: a remote job would launch a real kernel and the CLI cannot cancel it. "
            "Check the code on the local twin instead, or push by hand."
        )
        return 0
    if not dry and not yes:
        print("\nnot started: pass --yes to pay %.1f minutes, or --dry to check the command for 1 minute." % minutes)
        return 2

    if not dry and steps is None and any("{steps}" in stage for stage in job.stages):
        # a stage that carries {steps} has no step count in the command itself: dropping the pair
        # hands the bench its own default and the gate then reads a curve that never ran (id
        # 20261205-011717 ran 100 steps of a 30,000-step job and recorded "ran" for it)
        print(
            "\nnot started: this job's stages carry {steps}; pass --steps N. A real run with "
            "no --steps drops the flag, the bench trains its own default, and the gate reads it as "
            "the full arm."
        )
        return 3

    if job.gpu:
        from trainer import gpulock  # noqa: PLC0415

        try:
            gpulock.hold()  # a bench has no lock of its own, and two jobs on this card ruin both numbers
        except SystemExit as exc:
            print("\nnot started: %s" % exc)
            return 3

    LOG_DIR.mkdir(exist_ok=True)
    log = LOG_DIR / ("%s-%s.log" % (name, _stamp()))
    text = ""
    for stage in job.cmd(seeds, steps, dry):
        from bench.data_guard import check_argv  # noqa: PLC0415  (jobs stays importable without torch)

        check_argv(stage)
        argv = stage
        started = datetime.datetime.now()
        with log.open("a", encoding="utf-8") as fh:
            fh.write("\n$ %s\n" % " ".join(stage))
            fh.flush()
            rc = proc.run(argv, stdout=fh, stderr=subprocess.STDOUT, check=False).returncode
        took = (datetime.datetime.now() - started).total_seconds() / 60.0
        text += log.read_text(encoding="utf-8", errors="replace")
        print("stage done rc=%d in %.1f min" % (rc, took))
        if rc != 0:
            print("FAILED rc=%d. Log: %s\nNothing below is a result; read the log." % (rc, log))
            _record(name, "ERROR rc=%d" % rc, "%.1f" % took, log, dry)
            return rc

    m = _parse(text)
    print("\n== RESULT %s\n%s" % (name, _summary(text, m)))
    if job.block:
        verdict, ok = job.block(m)
        _record(name, ("DRY / " if dry else "") + verdict, "%.1f" % minutes, log, dry)
        print("  gate     %s" % job.gate)
        print("  VERDICT  %s" % verdict)
        if verdict.startswith("NO RESULT"):
            print(
                "  next     nothing. This run produced no number to gate on: read the log, fix the "
                "command, run again. Do not record a verdict."
            )
        else:
            print("  next     %s" % (job.next_pass if ok else job.next_fail))
        if dry:
            print("  NOTE     dry run: 20 steps is not a result. Re-run with --yes for the real horizon.")
        return 0 if ok else 1
    _record(name, ("DRY / " if dry else "") + "ran", "%.1f" % minutes, log, dry)
    print("  gate     %s" % job.gate)
    print("  log      %s" % log)
    return 0


def _record(name: str, verdict: str, minutes: str, log: pathlib.Path, dry: bool) -> None:
    LOG_DIR.mkdir(exist_ok=True)
    with (LOG_DIR / "results.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps({"job": name, "verdict": verdict, "minutes": minutes, "log": str(log), "at": _stamp()}) + "\n"
        )
    if dry:
        print("  log      %s" % log)
        print("  dry run: not written to docs/RUNLOG.md")
        return
    RUNLOG.parent.mkdir(parents=True, exist_ok=True)
    new = not RUNLOG.exists()
    with RUNLOG.open("a", encoding="utf-8") as fh:
        if new:
            fh.write(
                "# Run log\n\nAppended by `python -m tools.jobs run`. One row per launch.\n\n"
                "| when | job | verdict | minutes | log |\n|---|---|---|---:|---|\n"
            )
        fh.write("| %s | %s | %s | %s | `%s` |\n" % (_stamp(), name, verdict, minutes, log))
    print("  log      %s\n  recorded docs/RUNLOG.md" % log)


# The order to spend GPU time in, cheapest decision first. The plan is the authority; this list only
# says what to do when nobody has a better idea, and what must not be started unasked.
ORDER: list[tuple[str, str]] = [
    ("verify", "never spend GPU minutes on a tree that does not pass its own checks"),
    ("fp-decide2k", "14 min free, local: the paired fp control that prices the fresh schedule apart from the grid"),
    ("fp-decide4k", "22 min free, local: the matched control that prices the grid at 4,000 steps too"),
    ("emb4-8k", "97 min free, local: does the 4-bit tied embedding stay inside the noise at 8,000 steps"),
    ("f135-tok", "10-15 min: the flagship body's tok/s on 2xT4, one session, kernel already pushed"),
    ("t12.6-gqa", "49 min: settles whether n_kv=2 (-12.5% params) is free at reference scale"),
    ("f1-variance", "54 min: the only falsifier that can RAISE the quality ceiling"),
    ("ship-emb4", "the artifact decision, 6.82 MiB instead of 7.45; 3.1 h on Kaggle, 20 h here"),
    ("ship-combo", "the structure decision, 5.83 MiB; run it only after emb4 has a verdict"),
]


def cmd_next() -> int:
    print("do these in order; each line is one command and one number\n")
    for i, (name, why) in enumerate(ORDER, 1):
        job = JOBS[name]
        print("%d. %-18s %6.1f min  %s" % (i, name, job.minutes(3), why))
        print("   python -m tools.jobs run %s --yes" % name)
        twin = "kaggle-" + name
        if twin in JOBS:
            print("   python -m tools.jobs run %s --yes   (about 3.1 h of the 30 GPU-h week)" % twin)
        print()
    print("\nnot without being asked: ship-emb4 and ship-combo change the artifact.")
    print("a delta below the gate is a null. do not rerun it with other seeds.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="turnkey jobs for this repo")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="every job with its cost and gate")
    sub.add_parser("doctor", help="GPU, lock, data files, git state")
    sub.add_parser("next", help="the order to spend GPU time in")
    run = sub.add_parser("run", help="launch one job")
    run.add_argument("name", choices=sorted(JOBS))
    run.add_argument("--seeds", type=int, default=3)
    run.add_argument("--steps", type=int, default=0)
    run.add_argument("--dry", action="store_true", help="20 steps, 1 seed: does the path run at all")
    run.add_argument("--yes", action="store_true", help="pay the quoted minutes")
    args = ap.parse_args(argv)
    if args.cmd == "list":
        return cmd_list()
    if args.cmd == "doctor":
        return cmd_doctor()
    if args.cmd == "next":
        return cmd_next()
    return cmd_run(args.name, args.seeds, args.steps or None, args.dry, args.yes)


if __name__ == "__main__":
    sys.exit(main())
