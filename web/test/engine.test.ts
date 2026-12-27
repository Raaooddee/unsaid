import { existsSync, readFileSync } from "node:fs";
import { expect, test } from "vitest";
import * as ort from "onnxruntime-web/wasm";
import samples from "../../data/samples.json";
import saved from "../src/sample-results.json";
import { Engine } from "../src/engine";
import type { Result } from "../src/pipeline";

// The models are too large for git, so this runs only where they have been built.
const dir = new URL("../public/models/", import.meta.url);
const here = existsSync(new URL("manifest.json", dir));

test.skipIf(!here)("the browser engine finds what the Python pipeline found", { timeout: 300_000 }, async () => {
  // Node cannot fetch file URLs, so hand the runtime its files directly.
  const dist = new URL("../node_modules/onnxruntime-web/dist/", import.meta.url);
  ort.env.wasm.wasmPaths = { mjs: new URL("ort-wasm-simd-threaded.mjs", dist).href };
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmBinary = new Uint8Array(readFileSync(new URL("ort-wasm-simd-threaded.wasm", dist))).buffer;
  const files: Record<string, string[]> = JSON.parse(readFileSync(new URL("manifest.json", dir), "utf8")).files;
  const engine = await Engine.create(async (n) => new Uint8Array(Buffer.concat(files[n].map((f) => readFileSync(new URL(f, dir))))));
  for (const s of samples) {
    const got = await engine.check(s.transcript, s.note);
    const want = (saved as Record<string, Result>)[s.id];
    expect(got.omissions.map((o) => [o.line, o.tier])).toEqual(want.omissions.map((o) => [o.line, o.tier]));
    got.omissions.forEach((o, i) => expect(o.missing).toBeCloseTo(want.omissions[i].missing, 1));
  }
});
