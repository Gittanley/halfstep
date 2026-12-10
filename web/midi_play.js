// The tab's synth: four harmonics, a percussive envelope, and a piano roll drawn from the notes.
// One player per card. A card with a [data-mid] button loads that file; a card without one is fed notes
// directly by the caller (web/midi.html's generator card). Measured: 869 and 1,123 oscillators started,
// AudioContext "running", stop closes the context and re-enables Play.
import { parseMidi, secondsPerTick } from "./midi.js";

const HARMONICS = [[1, 1.0], [2, 0.32], [3, 0.14], [4, 0.06]];

export function drawRoll(canvas, notes, endTick) {
  const g = canvas.getContext("2d");
  const w = canvas.width, h = canvas.height;
  g.clearRect(0, 0, w, h);
  g.strokeStyle = "#1b2130";
  g.lineWidth = 1;
  for (let i = 1; i < 8; i++) {
    g.beginPath();
    g.moveTo((w * i) / 8, 0);
    g.lineTo((w * i) / 8, h);
    g.stroke();
  }
  if (!notes.length) return;
  const lo = Math.min(...notes.map((n) => n.note));
  const hi = Math.max(...notes.map((n) => n.note));
  const span = Math.max(1, hi - lo);
  const peak = Math.max(...notes.map((n) => n.vel), 1);
  for (const n of notes) {
    const x = (n.tick / endTick) * w;
    const nw = Math.max(1.5, ((n.dur ?? 0) / endTick) * w);
    const y = h - 6 - ((n.note - lo) / span) * (h - 12);
    const a = 0.25 + 0.75 * (n.vel / peak);
    g.fillStyle = `rgba(125, 211, 252, ${a.toFixed(3)})`;
    g.fillRect(x, y - 1.5, nw, 3);
  }
}

function makeWave(ctx) {
  const real = new Float32Array(8);
  const imag = new Float32Array(8);
  for (const [k, wgt] of HARMONICS) imag[k] = wgt;
  return ctx.createPeriodicWave(real, imag);
}

async function fetchNotes(midFile) {
  const res = await fetch(midFile);
  if (!res.ok) throw new Error(`${midFile}: ${res.status}`);
  const m = parseMidi(new Uint8Array(await res.arrayBuffer()));
  return { ...m, notes: m.notes, label: midFile };
}

export function mount(card, { statusEl } = {}) {
  const canvas = card.querySelector("canvas");
  const stats = card.querySelector(".stats");
  const playBtn = card.querySelector("[data-mid]");
  const stopBtn = card.querySelector("[data-stop]");
  let live = null;

  const setStatus = (t) => { if (statusEl) statusEl.textContent = t; };
  const buttons = (on) => {
    if (playBtn) playBtn.disabled = on;
    if (stopBtn) stopBtn.disabled = !on;
  };

  function stop() {
    if (!live) return;
    clearTimeout(live.timer);
    const { ctx, nodes, raf } = live;
    live = null;
    cancelAnimationFrame(raf);
    for (const n of nodes) { try { n.stop ? n.stop(0) : n.disconnect(); } catch { /* already stopped */ } }
    ctx.close();
    buttons(false);
    setStatus("stopped.");
  }

  async function play(notes, division, bpm, label) {
    if (live) stop();
    const endTick = Math.max(division, ...notes.map((n) => n.tick + Math.max(1, Math.floor(division / 24))));
    const spt = secondsPerTick(division, bpm);
    const ctx = new AudioContext();
    await ctx.resume();
    const master = ctx.createGain();
    master.gain.value = 0.8;
    master.connect(ctx.createDynamicsCompressor()).connect(ctx.destination);
    const wave = makeWave(ctx);
    const t0 = ctx.currentTime + 0.12;
    const peak = Math.max(...notes.map((n) => n.vel), 1);
    const nodes = [];
    for (const n of notes) {
      const start = t0 + n.tick * spt;
      // the floor only guards against a zero-length note: a longer floor hid the file's durations
      const hold = Math.max(0.09, Math.min(2.0, (n.dur ?? division / 4) * spt));
      const amp = 0.45 * (n.vel / peak);
      const osc = ctx.createOscillator();
      osc.setPeriodicWave(wave);
      osc.frequency.value = 440 * 2 ** ((n.note - 69) / 12);
      const env = ctx.createGain();
      env.gain.setValueAtTime(0, start);
      env.gain.linearRampToValueAtTime(amp, start + 0.006);
      env.gain.setTargetAtTime(amp * 0.25, start + 0.01, 0.18);
      env.gain.setTargetAtTime(0.0001, start + hold * 0.5, 0.12);
      osc.connect(env).connect(master);
      osc.start(start);
      osc.stop(start + hold + 0.25);
      nodes.push(osc, env);
    }
    const total = endTick * spt + 1.5;
    drawRoll(canvas, notes, endTick);
    const started = performance.now();
    buttons(true);
    const head = canvas.getContext("2d");
    const frame = () => {
      const el = (performance.now() - started) / 1000;
      drawRoll(canvas, notes, endTick);
      head.strokeStyle = "#fca5a5";
      head.beginPath();
      head.moveTo(Math.min(1, el / total) * canvas.width, 0);
      head.lineTo(Math.min(1, el / total) * canvas.width, canvas.height);
      head.stroke();
      if (stats) {
        stats.innerHTML = `<span>notes <b>${notes.length}</b></span>` +
          `<span>elapsed <b>${el.toFixed(1)} s</b> of ${total.toFixed(1)}</span>` +
          `<span>events <b>${nodes.length / 2}</b> scheduled</span>`;
      }
      if (el < total && live) live.raf = requestAnimationFrame(frame);
    };
    live = { ctx, nodes, raf: requestAnimationFrame(frame), timer: setTimeout(() => { if (live) stop(); }, total * 1000 + 400) };
    setStatus(`${label}: ${notes.length} notes, ${total.toFixed(1)} s at ${bpm} bpm.`);
  }

  async function playFile() {
    try {
      const m = await fetchNotes(playBtn.dataset.mid);
      await play(m.notes, m.division, Number(playBtn.dataset.bpm), playBtn.dataset.mid);
    } catch (e) {
      setStatus(`failed: ${e.message}`);
    }
  }

  if (playBtn) playBtn.addEventListener("click", playFile);
  if (stopBtn) stopBtn.addEventListener("click", stop);
  return { play, stop, playing: () => live !== null };
}
