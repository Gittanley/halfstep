"""WikiText-2 raw training text as token ids for the Pythia conversion runs."""

from __future__ import annotations

import pyarrow.parquet as pq


def wikitext_train_ids(tok, path: str = "data/hf/wt2raw/wikitext-2-raw-v1/train-00000-of-00001.parquet") -> list[int]:
    table = pq.read_table(path, columns=["text"])
    text = "\n".join(t for t in table.column("text").to_pylist() if t.strip())
    return tok.encode(text).ids
