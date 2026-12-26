import { defineConfig } from "vite";

// Cross-origin isolation lets WebAssembly use several threads. vercel.json sends the same headers.
const headers = { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" };
export default defineConfig({
  server: { headers, fs: { allow: [".."] } },
  preview: { headers },
  worker: { format: "es" },
  optimizeDeps: { exclude: ["onnxruntime-web"] },
});
