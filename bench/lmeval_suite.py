"""P19.1: the shipped artifact scored by lm-eval, the standard harness.

Every capability statement in this repo so far is about nats on TinyStories. That says nothing about
whether the model answers a question, so the honest form of the claim is a benchmark table with real
numbers - including the zeros. A 29.6M model trained on TinyStories should score near chance on ARC,
PIQA, HellaSwag and WinoGrande; if it does, that number is the answer to "does it score on
benchmarks", and it is the baseline any larger run has to beat.

The wrapper speaks text only: SentencePiece in, ids out, the model's own vocabulary. Scoring is exact
teacher forcing over the continuation, greedy flag included.

Run:  python -u -m bench.lmeval_suite --limit 200
      python -u -m bench.lmeval_suite --tasks piqa --limit 4      (smoke)
Cost: a forward pass is 9 ms at 512 tokens, so 200 samples of a 4-way multiple choice is minutes.
"""

import argparse
import json
import pathlib

import sentencepiece as spm
import torch

from trainer.configs import get
from trainer.export import load_compressed
from trainer.model import TinyLM

ARTIFACT = "model_ref_codes.npz"
TOKENIZER = "data/tokenizer/ts8k.model"
TASKS = ["lambada_openai", "piqa", "arc_easy", "hellaswag", "winogrande", "wikitext"]


def _lm_class():
    """Import inside the function: lm-eval pulls a large dependency graph and only this bench needs it."""
    from lm_eval.api.model import LM  # noqa: PLC0415

    class TinyLMAdapter(LM):
        """Greedy/teacher-forced interface over a shipped TinyLM artifact."""

        def __init__(self, artifact=ARTIFACT, tokenizer=TOKENIZER, device=None, max_gen=32, cfg=None):
            super().__init__()
            self.sp = spm.SentencePieceProcessor(model_file=tokenizer)
            self.model = TinyLM(cfg or get("reference").model)
            load_compressed(artifact, self.model)
            self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            self.model.to(self._device).eval()
            self._max_length = self.model.cfg.ctx
            self._max_gen = max_gen
            self.vocab_size = self.model.cfg.vocab

        # -- text <-> ids -------------------------------------------------------------------
        def tok_encode(self, text, add_bos=False):
            ids = self.sp.encode(text, out_type=int)
            return [self.sp.bos_id(), *ids] if add_bos and self.sp.bos_id() >= 0 else ids

        def tok_decode(self, ids):
            return self.sp.decode([int(i) for i in ids])

        def _logits(self, ids):
            x = torch.as_tensor([ids], device=self._device)
            with torch.inference_mode():
                return self.model(x)[0].float()

        def _score(self, ids, start):
            """Log-probs of ids[start:] given ids[:start]; the window keeps the last ctx tokens."""
            ids = ids[-(self._max_length) :]
            start = max(start - (len(ids) - len(ids[-(self._max_length) :])), 1) if False else start
            logits = self._logits(ids)
            lp = torch.log_softmax(logits, dim=-1)
            total, greedy = 0.0, True
            for pos in range(start, len(ids)):
                nxt = ids[pos]
                total += float(lp[pos - 1, nxt])
                greedy = greedy and int(lp[pos - 1].argmax()) == nxt
            return total, greedy

        # -- the harness interface ----------------------------------------------------------
        def loglikelihood(self, requests):
            out = []
            for req in requests:
                ctx, cont = req.args
                c_ids, k_ids = self.tok_encode(ctx), self.tok_encode(cont)
                if not k_ids:
                    out.append((0.0, True))
                    continue
                ids = (c_ids + k_ids)[-(self._max_length) :]
                out.append(self._score(ids, max(len(ids) - len(k_ids), 1)))
            return out

        def loglikelihood_rolling(self, requests):
            out = []
            for req in requests:
                ids = self.tok_encode(req.args[0])
                total = 0.0
                for i in range(0, len(ids), self._max_length):
                    chunk = ids[i : i + self._max_length]
                    if i:
                        chunk = [ids[i - 1], *chunk]
                    total += self._score(chunk, 1)[0]
                out.append(total)
            return out

        def generate_until(self, requests):
            out = []
            for req in requests:
                prompt, kwargs = req.args[0], req.args[1]
                until = kwargs.get("until", [])
                max_new = min(int(kwargs.get("max_gen_toks", self._max_gen)), self._max_gen)
                ids = self.tok_encode(prompt)
                for _ in range(max_new):
                    logits = self._logits(ids[-self._max_length :])
                    ids.append(int(logits[-1].argmax()))
                    text = self.tok_decode(ids[len(self.tok_encode(prompt)) :])
                    if until and any(u and u in text for u in until):
                        break
                out.append(self.tok_decode(ids[len(self.tok_encode(prompt)) :]))
            return out

    return TinyLMAdapter


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default=ARTIFACT)
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--limit", type=int, default=200, help="samples per task; 0 = the whole task")
    ap.add_argument("--out", default="logs/lmeval.json")
    ap.add_argument("--device", default="")
    args = ap.parse_args(argv)

    import lm_eval  # noqa: PLC0415

    lm = _lm_class()(args.artifact, TOKENIZER, args.device)
    res = lm_eval.simple_evaluate(
        model=lm,
        tasks=args.tasks,
        limit=args.limit or None,
        batch_size=1,
        write_out=False,
    )
    rows = {}
    for task, m in res["results"].items():
        rows[task] = {
            k: (round(v, 6) if isinstance(v, float) else v)
            for k, v in m.items()
            if k.endswith("acc,none") or "perplexity" in k or k == "alias"
        }
        print("%-18s %s" % (task, rows[task]))
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(
        json.dumps({"artifact": args.artifact, "limit": args.limit, "results": rows}, indent=1), encoding="utf-8"
    )
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
