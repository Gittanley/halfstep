/* halfstep -- Node harness for the WASM kernel.
 *
 * Two jobs, both cheap: check every logit position against the PyTorch reference, then time
 * generation. The timing here is the same kernel the browser runs, so a tok/s number measured here is
 * a floor for the browser (Node and V8 use the same wasm engine) and the harness says which one it is.
 *
 * Run: node wasm/bench.js [--gen 128] [--model web/model.bin] [--ref _tmp/ref_logits.npz]
 */
"use strict";
const fs = require("node:fs");
const path = require("node:path");

const args = Object.fromEntries(
  process.argv.slice(2).reduce((acc, a, i, all) => {
    if (a.startsWith("--")) acc.push([a.slice(2), all[i + 1]]);
    return acc;
  }, []),
);
const modelPath = args.model || "web/model.bin";
const wasmPath = args.wasm || "web/hst.wasm";
const genTokens = Number(args.gen || 128);

const bytes = fs.readFileSync(modelPath);
const mod = new WebAssembly.Module(fs.readFileSync(wasmPath));
const inst = new WebAssembly.Instance(mod, {});
const ex = inst.exports;
const mem = () => new Float32Array(inst.exports.memory.buffer);

// the model file is copied into wasm memory: one pointer, no streaming API to bind to
const heap = new Uint8Array(inst.exports.memory.buffer);
const ptr = (ex.__heap_base.value + 15) & ~15;
heap.set(bytes, ptr);
const parsed = ex.hst_init(ptr, bytes.length);
if (parsed < 0) throw new Error("hst_init failed: " + parsed);
const vocab = ex.hst_vocab();
const ctx = ex.hst_ctx();
const logitsAt = ex.hst_logits() >> 2;
// HST2 header is [magic, version, vocab, ctx, d, layers, heads, ffn] as little-endian int32
const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
const [d, nLayers, ffn] = [dv.getInt32(16, true), dv.getInt32(20, true), dv.getInt32(28, true)];

function argmax(arr, n) {
  let best = 0;
  for (let i = 1; i < n; i++) if (arr[i] > arr[best]) best = i;
  return best;
}

function sample(temp, topk) {
  const f = mem();
  if (temp <= 0) return argmax(f.subarray(logitsAt, logitsAt + vocab), vocab);
  const order = [...Array(vocab).keys()].sort((a, b) => f[logitsAt + b] - f[logitsAt + a]).slice(0, topk);
  const top = f[logitsAt + order[0]];
  const probs = order.map((t) => Math.exp((f[logitsAt + t] - top) / temp));
  const sum = probs.reduce((a, b) => a + b, 0);
  let r = Math.random() * sum;
  for (let i = 0; i < order.length; i++) {
    r -= probs[i];
    if (r <= 0) return order[i];
  }
  return order[0];
}

let ref = null;
const refPath = args.ref || "_tmp/ref_logits.npz";
if (fs.existsSync(refPath)) {
  const { execFileSync } = require("node:child_process");
  ref = JSON.parse(execFileSync("python", ["-c", `
import json, numpy as np
z = np.load(r"${refPath}")
print(json.dumps({"tokens": z["tokens"].tolist(), "logits": z["logits"].tolist()}))
`], { maxBuffer: 1 << 30 }).toString());
}

if (ref) {
  ex.hst_reset();
  let worst = 0;
  let worstPos = -1;
  for (let p = 0; p < ref.tokens.length; p++) {
    ex.hst_step(ref.tokens[p]);
    const f = mem();
    let pos = 0;
    for (let v = 0; v < vocab; v++) pos = Math.max(pos, Math.abs(f[logitsAt + v] - ref.logits[p][v]));
    if (pos > worst) { worst = pos; worstPos = p; }
  }
  const same = argmax(mem().subarray(logitsAt, logitsAt + vocab), vocab) === ref.logits.at(-1).reduce((b, x, i, a) => (x > a[b] ? i : b), 0);
  console.log(`check: worst |logit diff| ${worst.toExponential(2)} at position ${worstPos}; argmax agree ${same}`);
}

// timing: prompt, then generation, wall clock around the calls only
ex.hst_reset();
const prompt = [1, 2, 3, 4, 5, 6, 7, 8];
let t0 = process.hrtime.bigint();
for (const t of prompt) ex.hst_step(t);
const prefillMs = Number(process.hrtime.bigint() - t0) / 1e6;

ex.hst_reset();
for (const t of prompt) ex.hst_step(t);
t0 = process.hrtime.bigint();
let tok = prompt.at(-1);
const n = Math.min(genTokens, ctx - prompt.length - 1);
for (let i = 0; i < n; i++) {
  ex.hst_step(tok);
  tok = sample(0, 1); // argmax: the timing must not include sampling noise
}
const ms = Number(process.hrtime.bigint() - t0) / 1e6;
console.log(`prefill ${prompt.length} tok: ${prefillMs.toFixed(1)} ms (${(1000 * prompt.length / prefillMs).toFixed(1)} tok/s)`);
console.log(`generate ${n} tok: ${ms.toFixed(1)} ms = ${(1000 * n / ms).toFixed(1)} tok/s (${(ms / n).toFixed(2)} ms/token)`);
// from the header, not a hardcoded count: this line reported 29.6M params for a 6.3M model
const params = vocab * d + nLayers * (4 * d * d + 2 * d * ffn + 4 * d) + 2 * d;
const macs = 2 * params * n; // one forward pass is ~2 MACs per parameter
console.log(`params ${params.toLocaleString()} -> ${(macs / (ms / 1000) / 1e9).toFixed(2)} G-MAC/s`);
