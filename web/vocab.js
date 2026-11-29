// SentencePiece BPE encode/decode for the table in web/vocab.json (ts8k is a BPE model, model_type 2).
//
// The encoder is greedy merge-by-score: start from characters, repeatedly merge every occurrence of the
// adjacent pair whose concatenation is in the vocab and has the HIGHEST score (closest to 0 = earliest
// merge rank in training), until no pair merges. Choosing the lowest-scored pair instead returns junk, and
// a unigram Viterbi scores higher than sentencepiece and is still wrong: this table is BPE.
// Verified against python sentencepiece on 200/200 held-out lines (`tests/test_wasm_vocab.py`).

const SPACE = "\u2581";

export function makeVocab(table) {
  const ids = new Map();
  let longest = 1;
  for (let i = 0; i < table.pieces.length; i++) {
    ids.set(table.pieces[i], i);
    if (table.pieces[i].length > longest) longest = table.pieces[i].length;
  }
  const scores = table.scores;
  const unk = table.unk;
  const bytePiece = (b) => ids.get("<0x" + b.toString(16).toUpperCase().padStart(2, "0") + ">");

  function encode(text) {
    let s = text.normalize("NFKC").replace(/\s+/g, " ").trim();

    if (s.length === 0) return [];
    s = s.replace(/ /g, SPACE);
    if (!s.startsWith(SPACE)) s = SPACE + s;
    // symbols: {text, id or -1 for a raw character not in the vocab}
    const sym = [];
    for (const ch of s) sym.push({ text: ch, id: ids.get(ch) ?? -1 });
    for (;;) {
      // the merge table is ranked: apply the best-ranked merge to every occurrence, then look again
      let bestScore = -Infinity, bestPiece = null;
      for (let i = 0; i + 1 < sym.length; i++) {
        const joined = sym[i].text + sym[i + 1].text;
        const id = ids.get(joined);
        if (id === undefined || joined.length > longest) continue;
        if (scores[id] > bestScore) { bestScore = scores[id]; bestPiece = joined; }
      }
      if (bestPiece === null) break;
      const out = [];
      for (let i = 0; i < sym.length; i++) {
        if (i + 1 < sym.length && sym[i].text + sym[i + 1].text === bestPiece) {
          out.push({ text: bestPiece, id: ids.get(bestPiece) });
          i++;
        } else out.push(sym[i]);
      }
      if (out.length === sym.length) break;
      sym.length = 0;
      sym.push(...out);
    }
    const out = [];
    for (const x of sym) {
      if (x.id >= 0) { out.push(x.id); continue; }
      for (const b of new TextEncoder().encode(x.text)) {
        const id = bytePiece(b);
        out.push(id === undefined ? unk : id);
      }
    }
    return out;
  }

  function decodeTokens(tokenIds) {
    let s = "";
    for (const i of tokenIds) s += table.pieces[i] ?? "";
    return s.replaceAll(SPACE, " ");
  }

  // <|endoftext|> is not one piece: it decodes as "▁<", "|>", "<|", "endoft", "endoftext", so the marker is
  // detected per token id. Any of those pieces ends a story in this model.
  const eosIds = new Set();
  (table.pieces || []).forEach((p, i) => {
    if (/endoftext/.test(p) || /^[\u2581]?(<\|?|\|>|<)$/.test(p)) eosIds.add(i);
  });
  return { encode, decodeTokens, vocab: table.vocab, space: SPACE, eos: ids.get("<|endoftext|>") ?? -1, eosIds };
}
