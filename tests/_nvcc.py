"""Build a test kernel once per source bytes plus flags.

Three test modules each call nvcc twice and every call costs 15-22 s, so a full suite paid ~100 s
to rebuild binaries that had not changed. The key is the source content, so an edited kernel always
rebuilds and the stale-binary trap still holds: a failed compile can never leave an old exe behind
under the same key.
"""
import hashlib
import pathlib
import shutil
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD = ROOT / "trainer" / "csrc" / "build"


def build(cu, *flags):
    """Compile `cu` with -O3 -arch=native plus `flags`; return the binary path."""
    cu = pathlib.Path(cu)
    flags = ("-O3", "-arch=native", *flags)
    key = hashlib.sha1(cu.read_bytes() + "\0".join(flags).encode()).hexdigest()[:16]
    exe = BUILD / ("%s_%s.exe" % (cu.stem, key))
    if not exe.exists():
        if shutil.which("nvcc") is None:
            import pytest

            pytest.skip("nvcc not available")
        BUILD.mkdir(exist_ok=True)
        r = subprocess.run(["nvcc", *flags, "-o", str(exe), str(cu)],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert exe.exists(), "nvcc reported success but produced no binary"
    return exe


def compile_info(cu, *flags):
    """The -Xptxas -v build output, for the no-spill test.

    The log is cached under the same source-and-flags key as the binary: same input, same ptxas
    output, and an edited kernel misses the cache, so the check cannot go stale.
    """
    cu = pathlib.Path(cu)
    flags = ("-O3", "-arch=native", "-Xptxas", "-v", *flags)
    key = hashlib.sha1(cu.read_bytes() + "\0".join(flags).encode()).hexdigest()[:16]
    log = BUILD / ("%s_%s.log" % (cu.stem, key))
    if log.exists():
        return log.read_text(encoding="utf-8", errors="replace")
    if shutil.which("nvcc") is None:
        import pytest

        pytest.skip("nvcc not available")
    BUILD.mkdir(exist_ok=True)
    r = subprocess.run(["nvcc", *flags, "-o", str(BUILD / "spill_probe.exe"), str(cu)],
                       capture_output=True, text=True)
    info = r.stdout + r.stderr   # nvcc sends -Xptxas -v output to stdout on Windows
    assert r.returncode == 0, info
    log.write_text(info, encoding="utf-8")
    return info
