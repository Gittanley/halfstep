/* Score prose, do not eyeball it.
 *
 * Two modes against the shipped wasm kernel (web/hst.wasm) -- the same code the demo runs:
 *
 *   --text FILE     teacher-forced NLL of a reference text (stories split on <|endoftext|>).
 *                   Answers "which artifact models THIS prose best", which is not the same as
 *                   "which artifact writes shorter numbers".
 *   --samples N     free-run sampling at a given sampler setting (temp/topk/penalty), N seeds,
 *                   reporting self-NLL, distinct-2 and an 8-token repeat share.
 *
 * Run: node wasm/prose_eval.mjs --models web/model.bin,_tmp/model_old.bin --text _tmp/ref_prose.txt
 *      node wasm/prose_eval.mjs --models web/model.bin --samples 4 --temps 0.2,0.55 --topk 0 --penalty 1.1
 */
import fs from "node:fs";
import { makeVocab } from "../web/vocab.js";

const argOf = (name, dflt) => {
  const i = process.argv.indexOf("--" + name);
  return i > 0 ? process.argv[i + 1] : dflt;
};
const models = argOf("models", "web/model.bin").split(",");
const textPath = argOf("text", "");
const idsPath = argOf("ids", ""); // JSON array of token ids: scores a shard window with NO tokenizer in the loop
const nSamples = Number(argOf("samples", 0));
const temps = argOf("temps", "0.55").split(",").map(Number);
const nGen = Number(argOf("tokens", 200));
const topk = Number(argOf("topk", 0)); // 0 = the whole support, no truncation
const penalty = Number(argOf("penalty", 1.1));
const prompt = argOf("prompt", "Once upon a time, there was a little girl named Lily. She loved to play outside");

const V = makeVocab(JSON.parse(fs.readFileSync(argOf("vocab", "web/vocab.json"), "utf-8")));

function load(path) {
  const bytes = fs.readFileSync(path);
  const inst = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync("web/hst.wasm")), {});
  const ex = inst.exports;
  const heap = new Uint8Array(ex.memory.buffer);
  const ptr = (ex.__heap_base.value + 15) & ~15;
  heap.set(bytes, ptr);
  if (ex.hst_init(ptr, bytes.length) < 0) throw new Error("hst_init failed for " + path);
  return ex;
}

const rng = (seed) => {
  let s = seed >>> 0;
  return () => ((s ^= s << 13), (s ^= s >>> 17), (s ^= s << 5), ((s >>> 0) / 4294967296));
};

function nllAt(ex, id) {
  const vocab = ex.hst_vocab();
  const f = new Float32Array(ex.memory.buffer);
  const base = ex.hst_logits() >> 2;
  let top = -Infinity;
  for (let i = 0; i < vocab; i++) top = Math.max(top, f[base + i]);
  let sum = 0;
  for (let i = 0; i < vocab; i++) sum += Math.exp(f[base + i] - top);
  return top + Math.log(sum) - f[base + id];
}

// mean NLL of ids[1..] under the model, plus the share of tokens that are a model's top-1 pick
function teacherForced(ex, ids) {
  ex.hst_reset();
  ex.hst_step(ids[0]);
  let nll = 0;
  let hits = 0;
  for (let i = 1; i < ids.length; i++) {
    nll += nllAt(ex, ids[i]);
    ex.hst_step(ids[i]);
  }
  const n = Math.max(1, ids.length - 1);
  return { nll: nll / n, hits: hits / n, tokens: n };
}

function run(ex, temp, seed) {
  const vocab = ex.hst_vocab();
  const f32 = () => new Float32Array(ex.memory.buffer);
  const seen = new Set();
  const adj = (v, id) => (penalty === 1 || !seen.has(id) ? v : v > 0 ? v / penalty : v * penalty);
  const sample = (rnd) => {
    const f = f32();
    const base = ex.hst_logits() >> 2;
    let order = [...Array(vocab).keys()];
    if (topk > 0 && topk < vocab) {
      order = order.map((i) => [adj(f[base + i], i), i]).sort((a, b) => b[0] - a[0]).slice(0, topk).map((p) => p[1]);
    }
    const top = adj(f[base + order[0]], order[0]);
    const probs = order.map((t) => Math.exp((adj(f[base + t], t) - top) / temp));
    const sum = probs.reduce((a, b) => a + b, 0);
    let r = rnd() * sum;
    for (let i = 0; i < order.length; i++) {
      r -= probs[i];
      if (r <= 0) return order[i];
    }
    return order[0];
  };
  const rnd = rng(seed);
  ex.hst_reset();
  for (const t of V.encode(prompt)) ex.hst_step(t);
  const ids = [];
  let nll = 0;
  for (let i = 0; i < nGen; i++) {
    const id = sample(rnd);
    nll += nllAt(ex, id);
    ids.push(id);
    seen.add(id);
    ex.hst_step(id);
    if (V.eosIds.has(id)) break;
  }
  const bigrams = new Set();
  for (let i = 0; i + 1 < ids.length; i++) bigrams.add(ids[i] * 8192 + ids[i + 1]);
  let rep = 0;
  for (let i = 8; i < ids.length; i++) if (ids.slice(i - 8, i).includes(ids[i])) rep++;
  return {
    nll: nll / Math.max(1, ids.length),
    d2: ids.length > 1 ? bigrams.size / (ids.length - 1) : 0,
    rep: ids.length > 8 ? rep / (ids.length - 8) : 0,
    text: V.decodeTokens(ids),
  };
}

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);
const sd = (xs) => {
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, x) => a + (x - m) ** 2, 0) / Math.max(1, xs.length - 1));
};

for (const modelPath of models) {
  const ex = load(modelPath);
  if (idsPath) {
    const ids = JSON.parse(fs.readFileSync(idsPath, "utf-8"));
    const r = teacherForced(ex, ids);
    console.log(`${modelPath}  native-token nats ${r.nll.toFixed(4)} over ${r.tokens} tokens`);
  }
  if (textPath) {
    const raw = fs.readFileSync(textPath, "utf-8");
    const stories = raw.split("<|endoftext|>").map((s) => s.trim()).filter(Boolean);
    const rows = stories.map((s) => teacherForced(ex, V.encode(s)));
    const ns = rows.map((r) => r.nll);
    console.log(
      `${modelPath}  teacher-forced nats ${mean(ns).toFixed(4)} (sd ${sd(ns).toFixed(4)}, se ${(sd(ns) / Math.sqrt(ns.length)).toFixed(4)} of ${ns.length} stories)`,
    );
    console.log("   per story: " + ns.map((v) => v.toFixed(3)).join(" "));
  }
  for (const temp of temps) {
    if (!nSamples) continue;
    const rows = [];
    for (let s = 0; s < nSamples; s++) rows.push(run(ex, temp, 0x51ed + s * 7919));
    console.log(
      `${modelPath}  temp ${temp} topk ${topk} pen ${penalty}  self-nats ${mean(rows.map((r) => r.nll)).toFixed(4)}` +
        `  d2 ${mean(rows.map((r) => r.d2)).toFixed(3)}  rep ${mean(rows.map((r) => r.rep)).toFixed(3)}` +
        `  chars ${Math.round(mean(rows.map((r) => r.text.length)))}`,
    );
    console.log("   sample: " + JSON.stringify(rows[0].text.slice(0, 240)));
  }
}
