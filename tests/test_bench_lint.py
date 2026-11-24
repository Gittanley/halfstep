"""The linter earns its place only if it fires on the bugs it claims to catch."""

from __future__ import annotations

from tools.bench_lint import check, main

BAD = """
import argparse, json, pathlib

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/shards_full")
    ap.add_argument("--val", default="data/shards_valid")
    a = ap.parse_args()

    res = {}
    print("paired delta %+.4f" % 0.1)
    pathlib.Path("out.json").write_text(json.dumps(res))
    open("log.txt", "w").write("x")
"""


def test_every_check_fires_on_a_deliberately_bad_module(tmp_path):
    p = tmp_path / "bad.py"
    p.write_text(BAD, encoding="utf-8")
    found = "\n".join(check(p))
    assert "train default" not in found  # full and valid are the same corpus family
    assert "summary printed before the JSON write" in found
    assert "without encoding" in found


def test_corpus_mismatch_is_flagged(tmp_path):
    p = tmp_path / "bad.py"
    p.write_text(
        "import argparse\nap = argparse.ArgumentParser()\n"
        'ap.add_argument("--train", default="data/shards_wt2")\n'
        'ap.add_argument("--val", default="data/shards_valid")\n',
        encoding="utf-8",
    )
    assert "train default" in "\n".join(check(p))


def test_clean_module_and_strict_exit_code(tmp_path, capsys):
    p = tmp_path / "ok.py"
    p.write_text(
        'import json, pathlib\nres = {"a": 1}\n'
        'pathlib.Path("o.json").write_text(json.dumps(res), encoding="utf-8")\n'
        'print("paired delta %+.4f" % 1.0)\n',
        encoding="utf-8",
    )
    assert check(p) == []
    assert main([str(tmp_path), "--strict"]) == 0
    assert "0 finding(s)" in capsys.readouterr().out
