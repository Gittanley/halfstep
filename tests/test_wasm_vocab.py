"""The demo's JavaScript SentencePiece BPE encoder must reproduce the Python one exactly.

Skipped when node or the exported vocabulary is missing: the demo is a deliverable, not a build dependency.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
VOCAB = ROOT / "web" / "vocab.json"
MODEL = ROOT / "data" / "tokenizer" / "ts8k.model"

SAMPLES = [
    "Once upon a time there was a little girl named Lily.",
    "  spaces   and\nnewlines? ",
    "Tom and Anna went to the park to play with a red ball.",
    "Zyzzogeton and xylophone.",
    "",
]

pytestmark = pytest.mark.skipif(
    NODE is None or not VOCAB.exists() or not MODEL.exists(),
    reason="needs node plus web/vocab.json and the ts8k tokenizer",
)


def _js_encode(texts: list[str]) -> list[list[int]]:
    script = """
import fs from "node:fs";
import { makeVocab } from "./wasm/vocab.js";
const v = makeVocab(JSON.parse(fs.readFileSync("web/vocab.json", "utf8")));
const texts = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify(texts.map((t) => v.encode(t))));
"""
    proc = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        cwd=ROOT,
        input=json.dumps(texts),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_the_page_encoder_matches_sentencepiece_exactly():
    sp = pytest.importorskip("sentencepiece").SentencePieceProcessor(model_file=str(MODEL))
    assert _js_encode(SAMPLES) == [sp.encode(t, out_type=int) for t in SAMPLES]


def test_a_prompt_round_trips_through_the_page_decoder():
    script = """
import fs from "node:fs";
import { makeVocab } from "./wasm/vocab.js";
const v = makeVocab(JSON.parse(fs.readFileSync("web/vocab.json", "utf8")));
const text = "The dog ran fast. She was happy!";
console.log(v.decodeTokens(v.encode(text)));
"""
    proc = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert proc.stdout.strip() == "The dog ran fast. She was happy!"
