// Parity harness: run the shipped blob through the shipped wasm and dump logits for the python check.
//   node wasm/mnist_check.mjs > _tmp/mnist_wasm.json
import { readFileSync } from "node:fs";

const wasm = await WebAssembly.instantiate(readFileSync("web/mnist.wasm"), {});
const ex = wasm.instance.exports;
const mem = ex.memory;
const blob = readFileSync("web/mnist.bin");
const at = 4096; // well clear of the static data
new Uint8Array(mem.buffer, at, blob.length).set(blob);
const rc = ex.hstm_init(at);
if (rc !== 0) throw new Error(`hstm_init rc=${rc}`);
const n = ex.hstm_n_test();
const d = ex.hstm_n_in();
const out = { n, d, pred: [], label: [], logits0: [] };
const logits = new Float32Array(n * 10);
for (let i = 0; i < n; i++) {
  const p = ex.hstm_test_pixels(i) >>> 0;
  out.pred.push(ex.hstm_forward(p));
  out.label.push(ex.hstm_test_label(i));
  for (let k = 0; k < 10; k++) logits[i * 10 + k] = ex.hstm_logit(k);
}
out.logits = Array.from(logits);
out.agree = out.pred.filter((v, i) => v === out.label[i]).length;
console.log(JSON.stringify(out));
