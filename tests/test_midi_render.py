"""The renderer read 3-tuples while the corpus parser yields 5, so every render raised
`ValueError: too many values to unpack` (2026-12-02). One note is enough to pin it."""

import wave

import numpy as np

from bench.midi_corpus import parse
from zoo.midi_model import write_midi
from zoo.midi_render import render


def test_render_writes_audio_for_a_parsed_note(tmp_path):
    mid = tmp_path / "one.mid"
    write_midi(mid, [(0, 69, 100), (240, 72, 90)])
    assert len(parse(mid)["notes"]) == 2
    out = tmp_path / "one.wav"
    assert render(mid, out, bpm=120) == 2
    with wave.open(str(out), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    assert pcm.size > 0
    assert np.abs(pcm).max() > 1000, "silent render"
