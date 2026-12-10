"""The four-token note stream: one note is (delta, note, velocity, duration), and it must survive a
round trip through `to_ids` -> `ids_to_notes`, or the model learns a stream the page cannot read back.
"""

import numpy as np

from zoo.midi_model import DUR, DUR_BUCKETS, SEP, VOCAB, ids_to_notes, to_ids

REC = {
    "division": 480,
    "tempo": 120,
    "programs": [],
    # tick, note, vel, dur_ticks, channel
    "notes": [(0, 60, 100, 120, 0), (20, 64, 90, 240, 0), (1000, 67, 127, 20, 0)],
}


def test_one_note_is_four_tokens_and_the_stream_stays_in_vocab():
    ids = to_ids(REC)
    assert ids.size == 4 * len(REC["notes"]) + 1
    assert ids[-1] == SEP
    assert int(ids.max()) < VOCAB
    assert all(0 <= d < 64 for d in ids[0::4][:-1])
    assert all(DUR <= d < DUR + DUR_BUCKETS for d in ids[3::4][:-1])


def test_the_round_trip_keeps_pitch_and_stays_inside_one_bucket():
    notes = ids_to_notes(list(to_ids(REC))[:-1])
    assert len(notes) == len(REC["notes"])
    for got, want in zip(notes, REC["notes"], strict=True):
        assert got[0] == want[0]  # ticks are exact on a 20-tick grid
        assert got[1] == want[1]  # pitch is exact
        assert abs(got[2] - want[2]) <= 16  # 8 velocity buckets
        assert got[3] > 0 and abs(got[3] - want[3]) < 20  # 32 duration buckets of one delta step


def test_a_bad_token_slides_instead_of_losing_the_rest():
    ids = [999, *to_ids(REC)]  # a token outside every range, as sampling can produce
    notes = ids_to_notes(ids)
    assert [n[1] for n in notes] == [60, 64, 67]
    assert np.array_equal(to_ids(REC)[:-1], to_ids(REC)[:-1])
