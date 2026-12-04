"""bench/tokcard.py -- the tokenizer card behind docs/PLAYBOOK.md P12.2.

Three numbers decide whether a bigger vocab earns its embedding cost: tokens per word (compute),
bytes per token (the number that multiplies into epoch time), and single-token entity coverage
(whether a layer is still being spent spelling names). The last one is the gate: if 32k does not
move it, the bigger vocab is not paying for itself.

    python -m bench.tokcard --model data/tokenizer/en32k.model --corpus _tmp/enwik8_train.bin \
        --offset 99000000 --length 1000000
"""

from __future__ import annotations

import argparse
import collections
import json
import re

import sentencepiece as spm

WORD = re.compile(r"[A-Z][a-z]{2,}")


def card(sp, text):
    words = text.split()
    n_tokens = len(sp.encode(text))
    entities = collections.Counter(WORD.findall(text))
    common = [w for w, c in entities.items() if c >= 5]
    covered = sum(1 for w in common if len(sp.encode(w)) == 1)
    return {
        "vocab": sp.get_piece_size(),
        "bytes": len(text.encode("utf-8")),
        "tokens": n_tokens,
        "tokens_per_byte": n_tokens / max(len(text.encode("utf-8")), 1),
        "bytes_per_token": len(text.encode("utf-8")) / max(n_tokens, 1),
        "tokens_per_word": n_tokens / max(len(words), 1),
        "entities": len(common),
        "entity_single_token": covered / max(len(common), 1),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--length", type=int, default=1_000_000)
    a = ap.parse_args(argv)

    sp = spm.SentencePieceProcessor(model_file=a.model)
    with open(a.corpus, "rb") as f:
        f.seek(a.offset)
        text = f.read(a.length).decode("utf-8", errors="ignore")
    print(json.dumps(card(sp, text)))


if __name__ == "__main__":
    main()
