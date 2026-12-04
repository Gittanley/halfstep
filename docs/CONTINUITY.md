# Continuity: what keeps working when the agent does not

Written 2026-12-02 because the operator said it plainly: the free tier of the model driving this repo can
end at any time, there is no budget to replace it, and a full defuse needs grants -- which need metrics and
fame. This file is the partial defuse, and it is a standing constraint on how work is written, not a one-off
essay.

## 1. The threat, stated without euphemism

- The strongest asset in this project is not in the repo: it is the judgment applied each turn -- which
  experiment is worth its hours, which number is a trap, which claim is a lie.
- That asset can disappear between two messages. Everything that only exists in a chat transcript dies with
  it: decisions without reasons, "I'll remember to", half-finished reasoning.
- A weaker agent (or a human in six months) must be able to continue from the files alone. That is the
  testable definition of defused: **cold start, read four files, run one command, know what to do next.**

## 2. What is already defused

| asset | why it survives |
|---|---|
| `docs/PLAYBOOK.md` | the whole method with its gates, good for any agent, no chat context needed |
| `docs/PLAN.md` | parts 9-12 carry the ordered queue, each item with a gate and a cost |
| `docs/RUNBOOK.md` + `python -m tools.jobs next` | the machine, not a person, says what to run next |
| `docs/MEASURED.md` | every number with its protocol; append-only, so it cannot be quietly rewritten |
| `docs/SKELETON.md` + `docs/INDEX.md` | every function with its signature and line number, generated from code |
| `tools/jobs.py` | a registered job carries its cost, its gate and its verdict parser |
| 858 tests + `tools/check` | a weaker agent cannot merge a silent regression without the gate saying so |
| `audit.md` | the bug list is written down, with the fix and its pin, not remembered |

The rule that produced this table, and the one to keep: **no claim without the command that produced it, in
the same file.** A number in chat is worth nothing tomorrow; a number in `MEASURED.md` with its command is
worth everything.

## 3. What is not defused

- **Taste.** The record shows what was measured, not why the tenth idea was dropped before it cost a week.
  Partial fix, adopted now: when a plan item is refused, the refusal and its reason go into the plan
  (`PLAN.md` 12.10 is the first example).
- **The operator's context.** Preferences stated in conversation (plain language over protocol tables;
  GPU one job at a time; no new dependencies) live in `AGENTS.md` only if someone wrote them there. They are
  written there.
- **Fame.** Nothing public exists. A private repo cannot attract a grant, a star, or a contributor. This is
  the largest hole and it is not mine to close: the operator's call is whether a public demo page ships.

## 4. The standing rules that make the next agent better than a random one

1. **Write the reason, not just the result.** One line on why an arm was refused saves the next agent a week.
2. **Prefer the artifact a stranger can run.** A 200-byte command in a doc beats a paragraph of explanation.
3. **Keep `jobs next` honest.** Every pending experiment is registered with a cost in minutes and a numeric
   gate, so the next agent spends GPU time on order, not on taste.
4. **Never leave a decision in chat.** If it changes the plan, it goes into `PLAN.md` or `MEASURED.md`.
5. **Measured beats described.** Where a choice was made without measurement, say so in the line.

## 5. The grant pack: what a reviewer reads in ten minutes

Needed, in this order, because each one makes the next cheaper:

1. **A number that is ours and is checkable**: P12.1 (published-benchmark parity) then the ternary-vs-fp16
   comparison at 135M. Grants are not given for effort.
2. **A page anyone can open**: the in-tab compressor and generator (`web/`) served from a public URL. This is
   the fame lever and it also makes the metrics auditable by a stranger.
3. **A one-page statement**: what we claim (4.245 bits/param, verified tool use, runs in a tab), what we do
   not claim (world knowledge, MMLU at 135M), and the cost of the next stage (Kaggle weeks, or a rented
   GPU-month).
4. **Reproducibility**: `python -m tools.check` plus the exact commands from `MEASURED.md`.

## 6. The cold-start queue (usable with no chat history)

Ordered so that a weaker agent can execute each line without judgment:

1. `python -m tools.jobs doctor` -- is the box healthy? (read-only)
2. `python -m tools.jobs next` -- what to run, in the registry's order
3. `python -m tools.check` -- 11 gates, ~5.5 min; must say `VERDICT PASS`
4. The P12.1 harness: `python -u -m bench.thirdparty --model <hf-id or _tmp/smol135> --tasks hellaswag,piqa`
   -- reproduce a published number within 2 points, then record it in `MEASURED.md`
5. Everything after that is in `docs/PLAYBOOK.md` section 14, one row per stage, each with its gate.

## 7. What this file does not do

It does not make a weak agent strong. It makes the project's state legible so that strength is a question of
compute and time rather than of one session's memory. That is a partial defuse, and it is the only kind that
exists without money.
