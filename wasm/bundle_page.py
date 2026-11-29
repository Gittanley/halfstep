"""Bundle the demo into ONE html file: double-click it and it generates prose, no server, no downloads.

The served page (`web/index.html`) fetches three siblings, which file:// forbids. This packs the kernel
(base64, 30 KB), the tokenizer table and the weights (base64, 10.5 MiB -> 14 MB of text) into the page and
inlines `vocab.js` so nothing is imported. Output: `web/halfstep.html`.

    python -m wasm.bundle_page
"""

import base64
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
WEB = ROOT / "web"

FETCH_BLOCK = """  const [wasm, vocab, weights] = await Promise.all([
    fetch("hst.wasm").then((r) => r.arrayBuffer()),
    fetch("vocab.json").then((r) => r.json()),
    fetch("model.bin").then((r) => r.arrayBuffer()),
  ]);"""

INLINE_BLOCK = """  const b64 = (id) => {
    const s = atob($(id).textContent.trim());
    const out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out.buffer;
  };
  const [wasm, vocab, weights] = [b64("w64"), JSON.parse($("vjson").textContent), b64("m64")];"""

ASSETS = """<script id="w64" type="text/plain">{wasm}</script>
<script id="vjson" type="application/json">{vocab}</script>
<script id="m64" type="text/plain">{model}</script>
"""


def bundle() -> pathlib.Path:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    vocab_js = (WEB / "vocab.js").read_text(encoding="utf-8").replace("export function", "function")
    for old, new in (
        ('import { makeVocab } from "./vocab.js";', vocab_js),
        (FETCH_BLOCK, INLINE_BLOCK),
        (
            "Weights are\n  fetched once (10.5 MiB) and cached by the browser.",
            "This page is\n  self-contained: the kernel, the tokenizer table and the 10.5 MiB of weights are "
            "embedded in it.",
        ),
    ):
        if old not in html and old != new:
            raise SystemExit(f"bundle: page no longer contains {old[:60]!r}")
        html = html.replace(old, new)

    assets = ASSETS.format(
        wasm=base64.b64encode((WEB / "hst.wasm").read_bytes()).decode("ascii"),
        vocab=(WEB / "vocab.json").read_text(encoding="utf-8"),
        model=base64.b64encode((WEB / "model.bin").read_bytes()).decode("ascii"),
    )
    marker = '<script type="module">'
    if marker not in html:
        raise SystemExit("bundle: no module script in the page")
    html = html.replace(marker, assets + marker, 1)
    # one click, then prose: opening the file starts generation with the default prompt
    head, sep, tail = html.rpartition("};") if False else html.rpartition("};\n</script>")
    if not sep:
        raise SystemExit("bundle: could not find the end of the module script")
    html = head + '};\n$("go").onclick();  // one click: opening this file starts generating prose\n</script>' + tail
    out = WEB / "halfstep.html"
    out.write_text(html, encoding="utf-8")
    return out


def main() -> None:
    out = bundle()
    print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1048576:.2f} MiB, self-contained)")


if __name__ == "__main__":
    main()
