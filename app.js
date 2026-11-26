// Manual Assistant - web test version.
// Proves the pieces work in a phone browser: import a .mkpkg, keep it on the device, embed a question with the
// same model as the other apps, and run a (simplified) hybrid search: keywords + meaning + prepared tasks, fused by rank.
import * as ort from './lib/ort.wasm.min.mjs';
import sqlite3InitModule from './lib/sqlite3.mjs';
import { unzipSync } from './lib/fflate.mjs';
import { WordPiece } from './wordpiece.js';

const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const timings = {};
let sqlite3, embedder, kb;

function status(msg) { $('status').textContent = msg; }
const tick = () => new Promise(r => setTimeout(r, 0));
async function timed(name, fn) {
  const t = performance.now(); const r = await fn(); timings[name] = Math.round(performance.now() - t); return r;
}

// ------------------------------------------------------------------ storage (IndexedDB keeps the package on the device)
function idb() {
  return new Promise((res, rej) => {
    const r = indexedDB.open('manual-assistant', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('packages', { keyPath: 'id' });
    r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
  });
}
async function idbDo(mode, fn) {
  const db = await idb();
  return new Promise((res, rej) => {
    const tx = db.transaction('packages', mode); const req = fn(tx.objectStore('packages'));
    tx.oncomplete = () => res(req?.result); tx.onerror = () => rej(tx.error); tx.onabort = () => rej(tx.error);
  });
}
const savePackage = p => idbDo('readwrite', s => s.put(p));
const loadPackages = () => idbDo('readonly', s => s.getAll());
const clearPackages = () => idbDo('readwrite', s => s.clear());

// ------------------------------------------------------------------ model
async function loadEmbedder() {
  ort.env.wasm.wasmPaths = new URL('./lib/', location.href).href;
  ort.env.wasm.numThreads = 1;
  const parts = await (await fetch('model/parts.json')).json();
  const bufs = [];
  for (let i = 0; i < parts.files.length; i++) {
    status(`Loading the search model (${i + 1}/${parts.files.length})…`);
    bufs.push(new Uint8Array(await (await fetch('model/' + parts.files[i])).arrayBuffer()));
  }
  const all = new Uint8Array(bufs.reduce((a, b) => a + b.length, 0));
  let o = 0; for (const b of bufs) { all.set(b, o); o += b.length; }
  const session = await ort.InferenceSession.create(all, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  const tok = new WordPiece(await (await fetch('model/tokenizer.json')).json());
  return { session, tok };
}

async function embed(text) {
  const ids = embedder.tok.encode(text).map(BigInt);
  const L = ids.length;
  const t = a => new ort.Tensor('int64', BigInt64Array.from(a), [1, L]);
  const feeds = { input_ids: t(ids), attention_mask: t(ids.map(() => 1n)) };
  if (embedder.session.inputNames.includes('token_type_ids')) feeds.token_type_ids = t(ids.map(() => 0n));
  const out = await embedder.session.run(feeds);
  const h = out[embedder.session.outputNames[0]].data;   // [1, L, D]
  const D = h.length / L;
  const v = new Float32Array(D);
  if (kb.pooling === 'cls') v.set(h.subarray(0, D));
  else { for (let i = 0; i < L; i++) for (let d = 0; d < D; d++) v[d] += h[i * D + d]; for (let d = 0; d < D; d++) v[d] /= L; }
  let n = 0; for (const x of v) n += x * x; n = Math.sqrt(n);
  for (let d = 0; d < D; d++) v[d] /= n;
  return v;
}

// ------------------------------------------------------------------ knowledge base
function openDb(bytes) {
  const p = sqlite3.wasm.allocFromTypedArray(bytes);
  const db = new sqlite3.oo1.DB();
  const c = sqlite3.capi;
  const rc = c.sqlite3_deserialize(db.pointer, 'main', p, bytes.length, bytes.length,
    c.SQLITE_DESERIALIZE_FREEONCLOSE | c.SQLITE_DESERIALIZE_RESIZEABLE);
  if (rc) throw new Error('Could not open the manual database (code ' + rc + ')');
  return db;
}

function loadMatrix(db, sql, dim) {
  const keys = [], chunks = [];
  db.exec({ sql, rowMode: 'array', callback: r => { keys.push(r[0]); chunks.push(new Float32Array(r[1].slice().buffer)); } });
  const m = new Float32Array(keys.length * dim);
  chunks.forEach((c, i) => m.set(c, i * dim));
  return { keys, m, rows: keys.length };
}

async function openKb(bytes) {
  const db = await timed('open database', () => openDb(bytes));
  const meta = Object.fromEntries(db.selectArrays('SELECT key, value FROM meta'));
  const dim = +meta.embedding_dim;
  const k = { db, meta, dim, pooling: meta.pooling, prefix: meta.query_prefix ?? '' };
  await timed('load vectors', () => {
    k.vec = loadMatrix(db, 'SELECT n, vec FROM vectors ORDER BY n', dim);
    k.ivec = loadMatrix(db, 'SELECT intent, vec FROM intent_examples ORDER BY n', dim);
    k.idToN = new Map(db.selectArrays('SELECT id, n FROM passages'));
    k.targets = new Map();
    db.exec({ sql: 'SELECT intent, passage FROM intent_targets ORDER BY intent, rank', rowMode: 'array',
      callback: ([i, p]) => { if (!k.targets.has(i)) k.targets.set(i, []); k.targets.get(i).push(p); } });
  });
  return k;
}

function sims(mat, q) {
  const { m, rows } = mat, D = q.length, out = new Float32Array(rows);
  for (let r = 0, o = 0; r < rows; r++, o += D) { let s = 0; for (let d = 0; d < D; d++) s += m[o + d] * q[d]; out[r] = s; }
  return out;
}
function topK(s, k) {
  const idx = Array.from(s.keys());
  idx.sort((a, b) => s[b] - s[a] || a - b);
  return idx.slice(0, k);
}

const STOP = new Set(('a an the of to for in on at by with and or is are was be do does did can could should would ' +
  'how what which when where who why i me my we you your it its this that these those there here from as into ' +
  "about please tell show way ways get got make want need using use any some there's what's how's is there").split(' '));

function ftsTokens(q) {
  return (q.toLowerCase().match(/[a-z0-9][a-z0-9+\-/]*/g) || []).filter(t => !STOP.has(t) && t.length > 1);
}
function fts(tokens, k) {
  if (!tokens.length) return [];
  const match = tokens.map(t => '"' + t.replaceAll('"', '""') + '"').join(' OR ');
  return kb.db.selectValues('SELECT rowid FROM passages_fts WHERE passages_fts MATCH ? ORDER BY bm25(passages_fts, 3.0, 1.0, 1.0) LIMIT ?', [match, k]);
}

async function search(q) {
  const t0 = performance.now();
  const qv = await embed(kb.prefix + q);
  const tEmbed = performance.now() - t0;
  const pool = 60;
  const tokens = ftsTokens(q);
  const lists = [['keyword', 1.0, fts(tokens, pool)], ['meaning', 1.0, topK(sims(kb.vec, qv), pool).map(i => kb.vec.keys[i])]];
  // prepared tasks: best example per task, then the task's target passages (as engine.py's intent lists)
  const is = sims(kb.ivec, qv), best = new Map();
  for (let i = 0; i < is.length; i++) { const id = kb.ivec.keys[i]; if (!best.has(id) || is[i] > best.get(id)) best.set(id, is[i]); }
  const intents = [...best.entries()].sort((a, b) => b[1] - a[1]).slice(0, 3);
  const top = intents[0]?.[1] ?? 0;
  for (const [iid, s] of intents) {
    if (s < 0.70 || s < top - 0.06) continue;
    const ns = (kb.targets.get(iid) || []).map(p => kb.idToN.get(p)).filter(n => n !== undefined);
    if (ns.length) lists.push(['task:' + iid, 2.0 * s / top, ns]);
  }
  const score = new Map(), why = new Map();
  for (const [name, w, ns] of lists) ns.forEach((n, r) => {
    score.set(n, (score.get(n) || 0) + w / (10 + r + 1));
    if (!why.has(n)) why.set(n, []); why.get(n).push(name + ' #' + (r + 1));
  });
  const ranked = [...score.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, 10);
  const results = ranked.map(([n, s]) => {
    const [heading, path, doc, page, text] = kb.db.selectArray('SELECT heading, path, doc, printed_start, text FROM passages WHERE n = ?', [n]);
    return { n, score: +s.toFixed(4), heading, path: JSON.parse(path || '[]'), doc, page, text, why: why.get(n) };
  });
  return { q, ms: Math.round(performance.now() - t0), embedMs: Math.round(tEmbed), tokens, intents, results,
    lists: Object.fromEntries(lists.map(([n, , ns]) => [n, ns.slice(0, 10)])), vec8: Array.from(qv.slice(0, 8)) };
}

// ------------------------------------------------------------------ import
async function importPackage(buf) {
  status('Unpacking the manual package…'); await tick();
  const files = await timed('unpack', () => unzipSync(new Uint8Array(buf), { filter: f => f.name === 'kb.sqlite' || f.name === 'manifest.json' }));
  if (!files['kb.sqlite']) throw new Error('This is not a Manual Assistant package (no kb.sqlite inside).');
  const manifest = JSON.parse(new TextDecoder().decode(files['manifest.json']));
  status('Saving it on this device…'); await tick();
  await timed('save on device', () => savePackage({ id: manifest.manual_id, manifest, saved: new Date().toISOString(), kb: new Blob([files['kb.sqlite']]) }));
  return { manifest, bytes: files['kb.sqlite'] };
}

// ------------------------------------------------------------------ screen
function esc(s) { return String(s ?? '').replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])); }
function show(r) {
  $('results').innerHTML = `<p class="small">${r.results.length} results in ${r.ms} ms (question understood in ${r.embedMs} ms)</p>` +
    r.results.slice(0, 5).map(x => `<div class="card"><div class="path">${esc(x.path.slice(0, -1).join(' › '))}</div>
      <h3>${esc(x.heading)}</h3><p>${esc(x.text.slice(0, 320))}${x.text.length > 320 ? '…' : ''}</p>
      <div class="small">${esc(x.doc.toUpperCase())} page ${esc(x.page ?? '?')} · found by ${esc(x.why.join(', '))}</div></div>`).join('');
}
function showTimings() {
  $('timings').textContent = Object.entries(timings).map(([k, v]) => `${k}: ${(v / 1000).toFixed(1)} s`).join(' · ');
}

async function start(bytes, manifest) {
  kb = await openKb(bytes);
  if (!embedder) embedder = await timed('load model', loadEmbedder);
  $('manual').textContent = `${manifest.title} — kept on this device`;
  $('searchbox').hidden = false; status('Ready. Ask a question.'); showTimings();
  if (params.get('q')) { $('q').value = params.get('q'); show(await search(params.get('q'))); status('Ready.'); }
}

async function main() {
  try {
    if ('serviceWorker' in navigator && !params.has('report')) navigator.serviceWorker.register('sw.js').catch(() => {});
    if (navigator.storage?.persist) navigator.storage.persist().catch(() => {});
    sqlite3 = await timed('start database engine', () => sqlite3InitModule({ print: () => {}, printErr: () => {} }));

    if (params.has('report')) return selfTest();

    const saved = await loadPackages();
    if (saved.length) {
      status('Opening the manual saved on this device…'); await tick();
      const bytes = await timed('read from device', async () => new Uint8Array(await saved[0].kb.arrayBuffer()));
      await start(bytes, saved[0].manifest);
    } else status('No manual on this device yet. Tap "Add a manual" and choose a .mkpkg file.');
  } catch (e) { status('Problem: ' + e.message); console.error(e); }

  $('file').onchange = async ev => {
    const f = ev.target.files[0]; if (!f) return;
    try {
      const buf = await timed('read file', () => f.arrayBuffer());
      const { manifest, bytes } = await importPackage(buf);
      status('Opening the manual…'); await tick();
      await start(bytes, manifest);
    } catch (e) { status('Problem: ' + e.message); console.error(e); }
  };
  $('go').onclick = async () => {
    const q = $('q').value.trim(); if (!q || !kb) return;
    status('Searching…'); await tick();
    try { show(await search(q)); status('Ready.'); } catch (e) { status('Problem: ' + e.message); console.error(e); }
  };
  $('q').onkeydown = e => { if (e.key === 'Enter') $('go').click(); };
  $('forget').onclick = async () => { await clearPackages(); location.reload(); };
}

// PC-only check: ?report&pkg=<url> loads a package from the local test server, runs fixed questions and posts the results.
async function selfTest() {
  const out = { ok: false };
  try {
    const buf = await timed('download package', async () => (await fetch(params.get('pkg'))).arrayBuffer());
    const { manifest, bytes } = await importPackage(buf);
    const back = await timed('read from device', async () => new Uint8Array(await (await loadPackages())[0].kb.arrayBuffer()));
    out.savedSameSize = back.length === bytes.length;
    await start(back, manifest);
    out.fts5 = kb.db.selectValue("SELECT count(*) FROM passages_fts WHERE passages_fts MATCH 'memory'");
    out.tokens = embedder.tok.encode(kb.prefix + 'How do I fade-in a clip? Café — “quotes”');
    out.queries = [];
    for (const q of ['memory location', 'no sound on playback', 'how do I fade in a clip']) {
      const r = await search(q); r.results.forEach(x => delete x.text); out.queries.push(r);
    }
    out.ok = true;
  } catch (e) { out.error = e.message + '\n' + e.stack; }
  out.timings = timings;
  await fetch(params.get('report') || '/report', { method: 'POST', body: JSON.stringify(out) });
  status('self-test done');
}

main();
