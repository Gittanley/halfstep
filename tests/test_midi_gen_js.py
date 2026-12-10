"""the tab's writer must produce the same bytes as zoo/midi_model.py::write_midi.

web/midi_gen.js::writeMidi is the only copy of the writer the browser runs, and a drift there is silent:
the page would still play, and the file would no longer match the one the Python renderer tests cover.
"""

import pathlib
import shutil
import subprocess

import pytest

from bench.midi_corpus import parse
from zoo.midi_model import write_midi

ROOT = pathlib.Path(__file__).resolve().parents[1]
NOTES = [
    (0, 60, 100),
    (0, 64, 90),
    (240, 60, 80),  # the last one is a re-strike inside the first note
    (250, 72, 40),
    (480, 72, 127),
    (900, 55, 1),
]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not on PATH")
def test_the_browser_writes_the_same_bytes(tmp_path):
    py_file = tmp_path / "py.mid"
    js_file = tmp_path / "js.mid"
    write_midi(py_file, NOTES)
    script = tmp_path / "w.mjs"
    script.write_text(
        "import { writeMidi } from " + repr((ROOT / "web" / "midi_gen.js").as_uri()) + ";\n"
        "import fs from 'node:fs';\n"
        "fs.writeFileSync("
        + repr(str(js_file))
        + ", Buffer.from(writeMidi("
        + repr([{"tick": t, "note": n, "vel": v} for t, n, v in NOTES])
        + ")));\n",
        encoding="utf-8",
    )
    subprocess.run(["node", str(script)], check=True, capture_output=True)
    assert js_file.read_bytes() == py_file.read_bytes()


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not on PATH")
def test_the_file_states_a_tempo_and_varies_note_length(tmp_path):
    """One constant length made a chord, a pedal point and a staccato the same object."""
    js_file = tmp_path / "js.mid"
    script = tmp_path / "w.mjs"
    script.write_text(
        "import { writeMidi } from " + repr((ROOT / "web" / "midi_gen.js").as_uri()) + ";\n"
        "import fs from 'node:fs';\n"
        "fs.writeFileSync("
        + repr(str(js_file))
        + ", Buffer.from(writeMidi("
        + repr([{"tick": t, "note": n, "vel": v} for t, n, v in NOTES])
        + ")));\n",
        encoding="utf-8",
    )
    subprocess.run(["node", str(script)], check=True, capture_output=True)
    rec = parse(str(js_file))
    assert rec["tempo"] == 120
    assert len({n[3] for n in rec["notes"]}) >= 3, rec["notes"]
    assert len(rec["notes"]) == 6, rec["notes"]  # a length that stops at the next onset never clips one
