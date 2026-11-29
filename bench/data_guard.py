"""Refuse to score an arm on a corpus it never trained on.

Why: `bench/rule_screen.py` defaults `--val data/shards_wt2_valid`, and one chain passed only `--train
data/shards_full` (TinyStories). Every arm scored on wt2 text, landed at 10.06-10.07, and looked like a
perfectly good experiment for 46 minutes before anyone read the flag. The script did nothing wrong by its own
contract -- the contract was the bug.

So: train and val must name the same corpus. The corpus is read from each shard set's manifest `source`,
which is the only field that actually knows. A deliberate cross-corpus transfer test sets
FLOAT_OPS_ALLOW_CROSS=1 (or passes --allow-cross-corpus) and gets a loud banner instead of silence.

Raises SystemExit with a STOP line, so a shell chain stops instead of writing its `_done` marker.
"""

from __future__ import annotations

import json
import os
import pathlib
import re

TRAIN_FLAGS = ("--train", "--valid", "--val", "--valid-data", "--data")
ALLOW_ENV = "FLOAT_OPS_ALLOW_CROSS"


def corpus(shards: str) -> str:
    """Corpus family from the manifest source path: tinystories, wikitext2, gsm8k, ... or 'unknown'."""
    manifest = pathlib.Path(shards) / "manifest.json"
    try:
        source = json.loads(manifest.read_text(encoding="utf-8")).get("source", "")
    except (OSError, ValueError):
        return "unknown"
    parts = [p for p in re.split(r"[\\/]+", str(source)) if p]
    if len(parts) < 2 or parts[0] != "data":
        return "unknown"
    family = parts[1].lower()
    if family == "raw" and len(parts) >= 3:  # data/raw/wikitext2-test.txt
        family = re.split(r"[-_.]", parts[2])[0].lower()
    return family


def guard(train: str, val: str, allow: bool | None = None) -> None:
    if allow is None:
        allow = os.environ.get(ALLOW_ENV) == "1"
    a, b = corpus(train), corpus(val)
    if "unknown" in (a, b):
        return  # a jsonl or a set with no manifest: nothing to compare, stay out of the way
    if a == b:
        return
    if allow:
        print(
            "\n!! CROSS-CORPUS RUN: train on %s (%s), score on %s (%s). Intentional? %s clears this check.\n"
            % (train, a, val, b, ALLOW_ENV)
        )
        return
    raise SystemExit(
        "\nSTOP: train %s is corpus %r but val %s is corpus %r.\n"
        "Every number from this run would describe a corpus the model never saw, and it would look normal.\n"
        "Fix the --val path. For a deliberate transfer test: set %s=1.\n" % (train, a, val, b, ALLOW_ENV)
    )


def _values(argv: list[str], flags: tuple[str, ...]) -> list[str]:
    out = []
    for i, tok in enumerate(argv):
        if tok in flags and i + 1 < len(argv):
            out.append(argv[i + 1])
    return out


def check_argv(argv: list[str]) -> None:
    """Guard a command line before it is spawned. Any flag typo is argparse's problem; this is corpus."""

    def last(flags: tuple[str, ...]) -> str | None:
        vals = _values(argv, flags)
        return vals[-1] if vals else None

    train = last(("--train",))
    val = last(("--valid", "--val", "--valid-data"))
    if train and val:
        guard(train, val, allow="--allow-cross-corpus" in argv)
