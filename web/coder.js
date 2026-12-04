/* Arithmetic coder + model runner for the in-tab compressor.
 *
 * The numbers come from the same WASM kernel `web/index.html` uses, so a bit stream made here is made
 * by the artifact's own weights. Encoder and decoder call the identical `probs()` path, which is what
 * makes a round trip meaningful: any drift between the two sides shows up as a decode mismatch, not
 * as a slightly larger file.
 *
 * Ported from zoo/ac.py (32-bit coder, 16-bit probability resolution) so the browser number and the
 * Python number are the same measurement.
 */
const MASK = 0xffffffff, HALF = 0x80000000, QUARTER = 0x40000000, THREE_Q = 0xc0000000;
export const TOTAL = 1 << 16, MIN_FREQ = 2;

export function quantise(probs) {
  const n = probs.length;
  const cum = new Int32Array(n + 1);
  let s = 0;
  for (let i = 0; i < n; i++) s += probs[i];
  let acc = 0;
  for (let i = 0; i < n; i++) {
    acc += Math.max(MIN_FREQ, Math.floor((probs[i] / s) * TOTAL));
    cum[i + 1] = acc;
  }
  return [cum, acc];
}

export class Encoder {
  constructor() { this.low = 0; this.high = MASK; this.pending = 0; this.bits = []; }
  _emit(b) { this.bits.push(b); for (let i = 0; i < this.pending; i++) this.bits.push(1 - b); this.pending = 0; }
  write(lo, hi, total) {
    const rng = this.high - this.low + 1;
    this.high = this.low + Math.floor((rng * hi) / total) - 1;
    this.low = this.low + Math.floor((rng * lo) / total);
    for (;;) {
      if (this.high < HALF) this._emit(0);
      else if (this.low >= HALF) { this._emit(1); this.low -= HALF; this.high -= HALF; }
      else if (this.low >= QUARTER && this.high < THREE_Q) { this.pending++; this.low -= QUARTER; this.high -= QUARTER; }
      else break;
      this.low = (this.low << 1) >>> 0;
      this.high = ((this.high << 1) | 1) >>> 0;
    }
  }
  finish() {
    this.pending++;
    this._emit(this.low < QUARTER ? 0 : 1);
    const out = new Uint8Array(Math.ceil(this.bits.length / 8));
    for (let i = 0; i < this.bits.length; i++) out[i >> 3] |= this.bits[i] << (7 - (i & 7));
    return [out, this.bits.length];
  }
}

export class Decoder {
  constructor(data, nbits) {
    this.data = data; this.nbits = nbits; this.pos = 0;
    this.low = 0; this.high = MASK; this.code = 0;
    for (let i = 0; i < 32; i++) this.code = ((this.code << 1) | this._bit()) >>> 0;
  }
  _bit() {
    const i = this.pos++;
    return i >= this.nbits ? 0 : (this.data[i >> 3] >> (7 - (i & 7))) & 1;
  }
  target(total) { return Math.floor(((this.code - this.low + 1) * total - 1) / (this.high - this.low + 1)); }
  update(lo, hi, total) {
    const rng = this.high - this.low + 1;
    this.high = this.low + Math.floor((rng * hi) / total) - 1;
    this.low = this.low + Math.floor((rng * lo) / total);
    for (;;) {
      if (this.high < HALF) { /* nothing */ }
      else if (this.low >= HALF) { this.low -= HALF; this.high -= HALF; this.code -= HALF; }
      else if (this.low >= QUARTER && this.high < THREE_Q) { this.low -= QUARTER; this.high -= QUARTER; this.code -= QUARTER; }
      else break;
      this.low = (this.low << 1) >>> 0;
      this.high = ((this.high << 1) | 1) >>> 0;
      this.code = ((this.code << 1) | this._bit()) >>> 0;
    }
  }
}

export function pick(cum, target) {
  let lo = 0, hi = cum.length - 2;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (cum[mid] <= target) lo = mid; else hi = mid - 1;
  }
  return lo;
}

/* One cached step per byte, window restarted every `seq` bytes: the same truncation the Python coder
 * uses, so both sides only ever read bytes they already have. */
export class ModelRunner {
  constructor(ex, seq) {
    this.ex = ex; this.seq = seq;
    this.vocab = ex.hst_vocab();
    this.logits = new Float32Array(ex.memory.buffer, ex.hst_logits(), this.vocab);
    this.probs = new Float32Array(this.vocab);
    this.time = 0;
  }
  probsFor(p, prevByte) {
    const ex = this.ex;
    if (p % this.seq === 0) ex.hst_reset();  // same boundary as zoo/byte_lm_archive.py: p % seq == 1
    if (ex.hst_step(prevByte) !== 0) throw new Error("hst_step failed at " + p);
    const lg = this.logits;
    let mx = -Infinity;
    for (let i = 0; i < this.vocab; i++) if (lg[i] > mx) mx = lg[i];
    let s = 0;
    for (let i = 0; i < this.vocab; i++) { const v = Math.exp(lg[i] - mx); this.probs[i] = v; s += v; }
    for (let i = 0; i < this.vocab; i++) this.probs[i] /= s;
    return this.probs;
  }
}
