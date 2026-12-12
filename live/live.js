// Drishti live camera check. Runs the same CLIPSeg smoke model and scoring rules as the
// Colab notebook, inside the browser. The model (about 139 MB) downloads once from
// Hugging Face and is then cached by the browser.
import { AutoTokenizer, AutoProcessor, CLIPSegForImageSegmentation, RawImage, env } from './transformers.min.js';

const PROMPT = 'smoke', THRESHOLD = 0.4, MIN_AREA = 0.01, FAINT_LEVEL = 0.10, NIGHT_LEVEL = 60;
const W = 480, H = 270;
const $ = s => document.querySelector(s);
const vid = $('#lv-video'), ov = $('#lv-ov'), st = $('#lv-status'), btn = $('#lv-go');
const work = document.createElement('canvas'); work.width = W; work.height = H;
const wctx = work.getContext('2d', { willReadFrequently: true });
const pc = document.createElement('canvas'); pc.width = 352; pc.height = 352;
const pctx = pc.getContext('2d', { willReadFrequently: true });
let tok, proc, model, loading = null, running = false, stream = null, log = [];

env.allowLocalModels = false;

function status(t) { st.textContent = t; }
const navCam = document.querySelector('#nav a[href="#camera"]');
const badge = document.createElement('span'); badge.id = 'lv-badge';
badge.style.cssText = 'margin-left:auto;font-size:11px;font-variant-numeric:tabular-nums;opacity:.75';
if (navCam) navCam.appendChild(badge);
function setBadge(t) { badge.textContent = t; }

async function load() {
  if (model) return;
  if (!loading) loading = (async () => {
    const seen = {};
    const cb = p => {
      if (p.status === 'progress' && p.total) { seen[p.file] = [p.loaded, p.total];
        const a = Object.values(seen).reduce((s, v) => s + v[0], 0), b = Object.values(seen).reduce((s, v) => s + v[1], 0);
        status(`Loading the camera model in the background: ${(a / 1e6).toFixed(0)} of ${(b / 1e6).toFixed(0)} MB`); setBadge(Math.min(99, Math.round(a / b * 100)) + '%'); }
    };
    status('Loading the camera model in the background…'); setBadge('…');
    tok = await AutoTokenizer.from_pretrained('Xenova/clipseg-rd64-refined', { progress_callback: cb });
    proc = await AutoProcessor.from_pretrained('Xenova/clipseg-rd64-refined', { progress_callback: cb });
    model = await CLIPSegForImageSegmentation.from_pretrained('Xenova/clipseg-rd64-refined', { dtype: 'q8', device: 'wasm', progress_callback: cb });
    // warm-up run so the first live frame is fast
    const blank = new RawImage(new Uint8ClampedArray(W * H * 3).fill(128), W, H, 3);
    await model({ ...tok([PROMPT], { padding: true, truncation: true }), ...(await proc(blank)) });
    status('Camera model ready. Pick a video and press Start.'); setBadge('ready');
  })();
  await loading;
}

// separable max filter (dilation with a k x k square)
function dilate(m, k) {
  const r = k >> 1, t = new Uint8Array(W * H), o = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) { const row = y * W;
    for (let x = 0; x < W; x++) { let v = 0; for (let d = -r; d <= r && !v; d++) { const xx = x + d; if (xx >= 0 && xx < W && m[row + xx]) v = 1; } t[row + x] = v; } }
  for (let x = 0; x < W; x++)
    for (let y = 0; y < H; y++) { let v = 0; for (let d = -r; d <= r && !v; d++) { const yy = y + d; if (yy >= 0 && yy < H && t[yy * W + x]) v = 1; } o[y * W + x] = v; }
  return o;
}
const median = a => { if (!a.length) return NaN; const s = Float32Array.from(a).sort(); return s[s.length >> 1]; };

async function scoreFrame() {
  wctx.drawImage(vid, 0, 0, W, H);
  const img = wctx.getImageData(0, 0, W, H), px = img.data, lum = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) lum[i] = 0.299 * px[i * 4] + 0.587 * px[i * 4 + 1] + 0.114 * px[i * 4 + 2];
  const r = { plume: 'none', area: 0, opacity: null, ringelmann: null, dark: false };
  if (median(lum.subarray(0, (H >> 1) * W)) < NIGHT_LEVEL) { r.dark = true; return [r, null]; }
  const image = new RawImage(new Uint8ClampedArray(px), W, H, 4).rgb();
  const ti = tok([PROMPT], { padding: true, truncation: true }), ii = await proc(image);
  const { logits } = await model({ ...ti, ...ii });
  const d = logits.data, n = 352 * 352, pd = pctx.createImageData(352, 352);
  for (let i = 0; i < n; i++) { const p = 255 / (1 + Math.exp(-d[i])); pd.data[i * 4] = pd.data[i * 4 + 1] = pd.data[i * 4 + 2] = p; pd.data[i * 4 + 3] = 255; }
  pctx.putImageData(pd, 0, 0);
  const sc = document.createElement('canvas'); sc.width = W; sc.height = H; const sctx = sc.getContext('2d', { willReadFrequently: true });
  sctx.drawImage(pc, 0, 0, W, H); const pr = sctx.getImageData(0, 0, W, H).data;
  const mask = new Uint8Array(W * H); let cnt = 0;
  for (let i = 0; i < W * H; i++) if (pr[i * 4] > THRESHOLD * 255) { mask[i] = 1; cnt++; }
  r.area = cnt / (W * H);
  if (r.area < MIN_AREA) return [r, mask];
  const k = Math.max(5, Math.round(0.04 * W)) | 1;
  const near = dilate(mask, 5), far = dilate(mask, k), ring = [];
  for (let i = 0; i < W * H; i++) if (far[i] && !near[i]) ring.push(lum[i]);
  if (ring.length < 50) { r.plume = 'unclear'; return [r, mask]; }
  const bg = median(ring); let dk = 0, op = 0, lift = 0, nb = 0;
  for (let i = 0; i < W * H; i++) if (mask[i]) { if (lum[i] < bg) { dk++; op += Math.min(1, Math.max(0, 1 - lum[i] / Math.max(bg, 1))); } else { nb++; lift += Math.min(1, Math.max(0, (lum[i] - bg) / Math.max(255 - bg, 1))); } }
  const share = dk / cnt;
  if (share > 0.6) { const o = op / Math.max(dk, 1); r.opacity = o;
    if (o < FAINT_LEVEL) r.plume = 'faint plume'; else { r.plume = 'dark smoke'; r.ringelmann = Math.round(5 * o); } }
  else if (share < 0.4) r.plume = (lift / Math.max(nb, 1)) < FAINT_LEVEL ? 'faint plume' : 'white plume';
  else r.plume = 'mixed';
  return [r, mask];
}

const COL = { 'dark smoke': [255, 59, 48], 'white plume': [0, 122, 255], 'mixed': [255, 149, 0], 'unclear': [255, 149, 0], 'faint plume': [142, 142, 147], 'none': [142, 142, 147] };
const LAB = { 'dark smoke': 'Dark smoke', 'white plume': 'White plume (steam or dust)', 'mixed': 'Unclear plume', 'unclear': 'Unclear plume', 'faint plume': 'Faint plume', 'none': 'No smoke' };

function paint(r, mask) {
  const c = ov.getContext('2d'); ov.width = W; ov.height = H; c.clearRect(0, 0, W, H);
  if (!mask || r.plume === 'none') return;
  const im = c.createImageData(W, H), [R, G, B] = COL[r.plume];
  for (let i = 0; i < W * H; i++) if (mask[i]) { im.data[i * 4] = R; im.data[i * 4 + 1] = G; im.data[i * 4 + 2] = B; im.data[i * 4 + 3] = 115; }
  c.putImageData(im, 0, 0);
}

function report(r, ms) {
  const t = vid.currentTime || 0; log.push({ t, ...r }); if (log.length > 40) log.shift();
  $('#lv-tag').textContent = r.dark ? 'Too dark to judge (night)' : `${LAB[r.plume]}${r.ringelmann != null ? ' · darkness ' + r.ringelmann + ' of 5' : ''}`;
  const day = log.filter(x => !x.dark), dk = day.filter(x => x.plume === 'dark smoke');
  const verdict = !day.length ? 'Waiting for daylight frames' : dk.length / day.length >= 0.2 ? 'Dark smoke seen' : day.some(x => x.plume === 'white plume' || x.plume === 'mixed') ? 'White or unclear plume' : 'No dark smoke';
  $('#lv-verdict').textContent = verdict;
  $('#lv-detail').textContent = `${log.length} readings · ${dk.length} with dark smoke · worst darkness ${Math.max(0, ...dk.map(x => x.ringelmann || 0))} of 5 · last check took ${(ms / 1000).toFixed(1)} s`;
  const s = $('#lv-ch'), w = s.clientWidth || 400, h = 110; s.setAttribute('viewBox', `0 0 ${w} ${h}`);
  const x = i => 28 + i * (w - 36) / 39, y = v => 6 + (h - 24) * (1 - v / 0.4);
  let o = [0, 0.2, 0.4].map(v => `<line x1="28" x2="${w - 8}" y1="${y(v)}" y2="${y(v)}" stroke="rgba(60,60,67,.18)"/><text x="22" y="${y(v) + 4}" text-anchor="end">${v}</text>`).join('');
  const line = (k, c) => { let p = ''; log.forEach((q, i) => { const v = k === 'op' ? (q.plume === 'dark smoke' ? q.opacity : null) : q.area; if (v == null) return; p += `${p ? 'L' : 'M'}${x(i).toFixed(1)} ${y(Math.min(v, 0.4)).toFixed(1)}`; }); return `<path d="${p}" fill="none" stroke="${c}" stroke-width="2.2"/>`; };
  s.innerHTML = o + line('area', '#8e8e93') + line('op', '#ff3b30');
}

async function loop() {
  while (running) {
    if (vid.readyState >= 2 && !vid.paused) {
      const t0 = performance.now();
      try { const [r, m] = await scoreFrame(); paint(r, m); report(r, performance.now() - t0); }
      catch (e) { status('Error: ' + e.message); running = false; break; }
      status('Checking live, about one frame every ' + Math.max(1, ((performance.now() - t0) / 1000)).toFixed(1) + ' s');
    }
    await new Promise(res => setTimeout(res, 150));
  }
}

function stopStream() { if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; } }
async function useSrc(kind, file) {
  stopStream(); log = []; ov.getContext('2d').clearRect(0, 0, ov.width, ov.height);
  if (kind === 'cam') { stream = await navigator.mediaDevices.getUserMedia({ video: { width: 960 } }); vid.srcObject = stream; }
  else { vid.srcObject = null; vid.src = file ? URL.createObjectURL(file) : `live/${kind}.mp4`; vid.loop = true; }
  vid.muted = true; await vid.play().catch(() => {});
}

document.querySelectorAll('[data-lv]').forEach(b => b.addEventListener('click', async () => {
  document.querySelectorAll('[data-lv]').forEach(x => x.setAttribute('aria-pressed', x === b));
  try { await useSrc(b.dataset.lv); } catch (e) { status('Could not open: ' + e.message); }
}));
$('#lv-file').addEventListener('change', e => { const f = e.target.files[0]; if (f) useSrc('file', f); });
btn.addEventListener('click', async () => {
  if (running) { running = false; btn.textContent = 'Start live check'; status('Stopped'); return; }
  if (!vid.src && !vid.srcObject) await useSrc('chimney');
  btn.disabled = true;
  try { await load(); } catch (e) { loading = null; status('Could not load the model: ' + e.message); btn.disabled = false; return; }
  btn.disabled = false; running = true; btn.textContent = 'Stop'; loop();
});
window.__drishtiLive = { load, scoreFrame, log: () => log };
// Start loading as soon as the page opens, so the model is ready by the time the camera screen is shown.
const startBg = () => load().catch(e => { loading = null; setBadge('offline'); status('Camera model could not load (' + e.message + '). The recorded run below still works.'); });
if (document.readyState === 'complete') setTimeout(startBg, 800); else addEventListener('load', () => setTimeout(startBg, 800));
