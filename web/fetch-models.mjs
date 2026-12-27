// Download the trained models from the GitHub release into public/models. Every file is checked against its hash.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";

const VERSION = "f6b135dc4a69"; // printed by scripts/package_web.py
const FROM = `https://github.com/Raaooddee/unsaid/releases/download/models-${VERSION}`;
const OUT = new URL("./public/models/", import.meta.url);
const sha = (b, n) => createHash("sha256").update(b).digest("hex").slice(0, n);

async function get(name, ok) {
  const path = new URL(name, OUT);
  if (existsSync(path) && ok(readFileSync(path))) return readFileSync(path);
  const r = await fetch(`${FROM}/${name}`);
  if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
  const b = Buffer.from(await r.arrayBuffer());
  if (!ok(b)) throw new Error(`${name}: wrong hash`);
  writeFileSync(path, b);
  return b;
}

mkdirSync(OUT, { recursive: true });
// Python wrote the version as the hash of its own JSON spacing, so rebuild that form before hashing.
const spaced = (files) => `{${Object.entries(files).map(([k, v]) => `"${k}": [${v.map((f) => `"${f}"`).join(", ")}]`).join(", ")}}`;
const manifest = JSON.parse(await get("manifest.json", (b) => sha(spaced(JSON.parse(b).files), 12) === VERSION));
for (const f of Object.values(manifest.files).flat()) await get(f, (b) => `${sha(b, 16)}.bin` === f);
console.log(`models ${VERSION} ready, ${(manifest.total / 1e6).toFixed(0)} MB`);
