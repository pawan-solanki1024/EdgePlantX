// Saves every file on first visit so the app also works with no internet.
const CACHE = "edgeplantx-v1";
const FILES = ["./", "index.html", "app.js", "treatment_rules.json", "manifest.webmanifest", "icon.svg",
  "models/disease_cam_fp32.onnx", "models/severity_fp32.onnx", "models/edgeplantx_meta.json", "models/gradcam_head.bin",
  "ort/ort.wasm.min.js", "ort/ort-wasm-simd-threaded.mjs", "ort/ort-wasm-simd-threaded.wasm"];
self.addEventListener("install", e => { e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES)).then(() => self.skipWaiting())); });
self.addEventListener("activate", e => { e.waitUntil(caches.keys().then(k => Promise.all(k.filter(n => n !== CACHE).map(n => caches.delete(n)))).then(() => self.clients.claim())); });
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET") return;
  e.respondWith(caches.match(e.request, {ignoreSearch: true}).then(r => r || fetch(e.request)));
});
