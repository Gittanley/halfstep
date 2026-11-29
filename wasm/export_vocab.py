"""Write the sentencepiece unigram table the browser needs as `web/vocab.json`.

The wasm kernel knows token ids, not text. The page therefore needs three things: the piece table with
each piece's log-probability (unigram Viterbi encode), and the two special ids. SentencePiece's own
normaliser (NFKC + the U+2581 space marker) is re-implemented in `wasm/vocab.js`, so this file stays a
plain dump of numbers and strings.

    python -m wasm.export_vocab --src data/tokenizer/ts8k.model --out web/vocab.json
"""

from __future__ import annotations

import argparse
import json
import pathlib

import sentencepiece as spm


def table(path: str | pathlib.Path) -> dict:
    sp = spm.SentencePieceProcessor(model_file=str(path))
    pieces = []
    for i in range(sp.get_piece_size()):
        pieces.append((sp.id_to_piece(i), round(sp.get_score(i), 5)))
    return {
        "vocab": sp.get_piece_size(),
        "unk": sp.unk_id(),
        "pieces": [p for p, _s in pieces],
        "scores": [s for _p, s in pieces],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="data/tokenizer/ts8k.model")
    ap.add_argument("--out", default="web/vocab.json")
    args = ap.parse_args()
    t = table(args.src)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} B, {t['vocab']} pieces)")


if __name__ == "__main__":
    main()
