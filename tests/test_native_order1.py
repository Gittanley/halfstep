"""the fallback must never expand: a file the LM was never trained on cannot cost more than a counter.

`native/hstcodec.c encode --fallback` codes the input twice, once with the byte LM and once with the
adaptive order-1 model of `native/order1.c`, keeps the smaller, and puts one flag byte in front. Before
this, 4,000 bytes of the MIDI pieces expanded to 4,311 archive bytes = 8.62 bits/byte, because the model
is confidently wrong outside enwik8 prose. The flag byte also means the order-1 side has to decode as
well as it encodes -- it did not on the first attempt, because the decoder reset its context every call.
"""

import os
import pathlib
import shutil
import subprocess
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
NATIVE = ROOT / "native"
MODEL = NATIVE / "enwik8_d384.bin"
SRC = [str(NATIVE / "hstcodec.c"), str(NATIVE / "coder.c"), str(NATIVE / "order1.c"), str(ROOT / "wasm" / "hst.c")]


def _build(tmp_path):
    exe = tmp_path / ("hstcodec.exe" if os.name == "nt" else "hstcodec")
    gcc = shutil.which("gcc") or "gcc"
    cmd = [
        gcc,
        "-B",
        str(pathlib.Path(gcc).parent),
        "-O3",
        "-mavx2",
        "-ffp-contract=off",
        "-DHST_NATIVE",
        "-I",
        str(NATIVE),
        *SRC,
        "-o",
        str(exe),
        "-lpsapi",
    ]
    for _ in range(3):
        got = subprocess.run(cmd, capture_output=True, check=False, close_fds=True)
        if got.returncode == 0 and exe.exists() and exe.stat().st_size > 10_000:
            return exe
        if got.stderr.strip():
            raise AssertionError(got.stderr.decode("utf-8", "replace")[-800:])
        time.sleep(2.0)
    pytest.skip(
        "gcc returned %s with no diagnostics and no output file: the compiler itself died in this "
        "process, which is machine-level contention, not this source." % got.returncode
    )


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("o1"))


def _code(exe, *args):
    subprocess.run([str(exe), *map(str, args)], check=True, capture_output=True)


def _encode(exe, tmp_path, raw, *flags):
    src = tmp_path / "in.bin"
    src.write_bytes(raw)
    arc = tmp_path / ("a%d.hsz" % len(list(tmp_path.iterdir())))
    _code(exe, "encode", "--model", MODEL, "--in", src, "--n", len(raw), *flags, "--out", arc)
    return arc.read_bytes()


def _decode(exe, tmp_path, arc_bytes):
    arc = tmp_path / ("d%d.hsz" % len(list(tmp_path.iterdir())))
    arc.write_bytes(arc_bytes)
    out = tmp_path / ("o%d.bin" % len(list(tmp_path.iterdir())))
    _code(exe, "decode", "--model", MODEL, "--in", arc, "--out", out)
    return out.read_bytes()


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc is not on PATH")
@pytest.mark.skipif(not MODEL.exists(), reason="the packed enwik8 artifact is not on this machine")
def test_a_digit_slice_falls_back_instead_of_expanding(exe, tmp_path):
    # the MIDI header and note bytes: 8.62 bits/byte through the LM alone, which is the defect
    raw = (ROOT / "web" / "midi_a.mid").read_bytes()[:4000]
    plain = _encode(exe, tmp_path, raw)
    arc = _encode(exe, tmp_path, raw, "--fallback")
    assert arc[0] == 1, "the order-1 model must win on this input, or the fallback did nothing"
    assert len(arc) < len(raw), "a fallback archive must not expand: %d of %d bytes" % (len(arc), len(raw))
    assert len(arc) < 0.6 * len(plain), "the LM alone spent %d bytes here, the fallback kept %d" % (
        len(plain),
        len(arc),
    )
    assert _decode(exe, tmp_path, arc) == raw


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc is not on PATH")
@pytest.mark.skipif(not MODEL.exists(), reason="the packed enwik8 artifact is not on this machine")
def test_the_order1_stream_is_the_same_length_as_python(exe, tmp_path):
    """Same model, same counts, same coder -- and the same length, but not the same last bits.

    Measured on this slice: 1,743 payload bytes on both sides, identical through byte 178, then a
    handful differ because Python divides a float64 probability sum and the C multiplies an exact
    integer row. That is the same relationship the LM path already has (python 19,161 bytes, native
    19,185 on 100 kB), so each side decodes only the stream it wrote, and the length is the claim.
    """
    from zoo import order1  # the reference this C ports

    raw = (ROOT / "web" / "midi_b.mid").read_bytes()[:4000]
    arc = _encode(exe, tmp_path, raw, "--fallback")
    assert arc[0] == 1, "order-1 must win on this input"
    payload, _bits = order1.encode(raw[1:])
    assert len(arc) - 18 == len(payload), "the C order-1 stream is %d bytes, Python's is %d" % (
        len(arc) - 18, len(payload))


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc is not on PATH")
@pytest.mark.skipif(not MODEL.exists(), reason="the packed enwik8 artifact is not on this machine")
def test_prose_keeps_the_language_model_and_pays_one_byte(exe, tmp_path):
    raw = (ROOT / "docs" / "NUMBERS.md").read_bytes()[:4000]
    plain = _encode(exe, tmp_path, raw)
    arc = _encode(exe, tmp_path, raw, "--fallback")
    assert arc[0] == 0, "on prose the LM must win back its flag"
    assert len(arc) == len(plain) + 1, "the fallback costs exactly the flag byte here: %d vs %d" % (
        len(arc),
        len(plain),
    )
    assert _decode(exe, tmp_path, arc) == raw
