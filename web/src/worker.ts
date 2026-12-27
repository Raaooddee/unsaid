import * as ort from "onnxruntime-web/wasm";
import wasm from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import mjs from "onnxruntime-web/ort-wasm-simd-threaded.mjs?url";
import { Engine } from "./engine";

ort.env.wasm.wasmPaths = { wasm, mjs };
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

type Manifest = { version: string; total: number; files: Record<string, string[]> };
let engine: Promise<Engine> | null = null;

async function load(): Promise<Engine> {
  const get = async (url: string, init?: RequestInit) => {
    const r = await fetch(url, init);
    if (!r.ok) throw new Error("The models could not be downloaded. Check your connection and try again.");
    return r;
  };
  const m: Manifest = await (await get("/models/manifest.json", { cache: "no-cache" })).json();
  // Cache storage can be missing or full (private windows); the download still works without it.
  const cache = await caches.open(`unsaid-${m.version}`).catch(() => null);
  let got = 0;
  const part = async (name: string) => {
    const url = `/models/${name}`;
    let r = await cache?.match(url);
    if (!r) {
      r = await get(url);
      await cache?.put(url, r.clone()).catch(() => {});
    }
    const b = new Uint8Array(await r.arrayBuffer());
    got += b.length;
    postMessage({ type: "download", got, total: m.total });
    return b;
  };
  return Engine.create(async (name) => {
    const parts: Uint8Array[] = [];
    for (const p of m.files[name]) parts.push(await part(p));
    const out = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
    parts.reduce((at, p) => (out.set(p, at), at + p.length), 0);
    return out;
  });
}

type Job = { id: number; transcript: string; note: string };
// One check at a time: a model session cannot run two at once.
let queue = Promise.resolve();
onmessage = ({ data }: MessageEvent<Job>) => {
  queue = queue.then(() => run(data));
};

async function run(data: Job) {
  try {
    engine ??= load();
    const e = await engine.catch((err) => {
      engine = null; // let the next click retry
      throw err;
    });
    const result = await e.check(data.transcript, data.note, (done, of) => postMessage({ type: "progress", id: data.id, done, of }));
    postMessage({ type: "result", id: data.id, result });
  } catch (err) {
    postMessage({ type: "error", id: data.id, message: err instanceof Error ? err.message : "Something went wrong while checking." });
  }
}
