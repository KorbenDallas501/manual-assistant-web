// Offline: keep the app and the search model on the device; serve them from the cache first.
const CACHE = 'ma-web-v1';
const FILES = ['./', 'index.html', 'app.js', 'wordpiece.js', 'manifest.webmanifest', 'icon-180.png', 'icon-512.png',
  'lib/ort.wasm.min.mjs', 'lib/ort-wasm-simd-threaded.mjs', 'lib/ort-wasm-simd-threaded.wasm',
  'lib/sqlite3.mjs', 'lib/sqlite3.wasm', 'lib/fflate.mjs', 'model/parts.json', 'model/tokenizer.json'];

self.addEventListener('install', e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES)).then(() => self.skipWaiting())));
self.addEventListener('activate', e => e.waitUntil(
  caches.keys().then(ks => Promise.all(ks.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  if (e.request.method !== 'GET') return;
  e.respondWith(caches.open(CACHE).then(async c => {
    const hit = await c.match(e.request, { ignoreSearch: true });
    if (hit) return hit;
    const res = await fetch(e.request);
    if (res.ok && new URL(e.request.url).origin === location.origin) c.put(e.request, res.clone());   // model parts land here
    return res;
  }));
});
