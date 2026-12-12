// Drishti live camera check. Same CLIPSeg smoke model and scoring rules as the Colab notebook.
// The model runs in a background worker (worker.js), so the video plays smoothly while it works.
const PROMPT = 'smoke', THRESHOLD = 0.4, MIN_AREA = 0.01, FAINT_LEVEL = 0.10, NIGHT_LEVEL = 60;
const W = 480, H = 270;
const $ = s => document.querySelector(s);
const vid = $('#lv-video'), ov = $('#lv-ov'), st = $('#lv-status'), btn = $('#lv-go');
const work = document.createElement('canvas'); work.width = W; work.height = H;
const wctx = work.getContext('2d', { willReadFrequently: true });
const pc = document.createElement('canvas'); pc.width = 352; pc.height = 352;
const pctx = pc.getContext('2d', { willReadFrequently: true });
const sc = document.createElement('canvas'); sc.width = W; sc.height = H;
const sctx = sc.getContext('2d', { willReadFrequently: true });
let ready = false, running = false, runId = 0, log = [], pending = {}, seq = 0, scene = 0, custom = false, fadeT = null;
const snap = $('#lv-snap'), snapLbl = $('#lv-snap-lbl');

const navCam = document.querySelector('#nav a[href="#camera"]');
const badge = document.createElement('span');
badge.style.cssText = 'margin-left:auto;font-size:11px;font-variant-numeric:tabular-nums;opacity:.75';
if (navCam) navCam.appendChild(badge);
const status = t => { st.textContent = t; };

// sample video: loaded with the page so it is ready to play
vid.src = 'live/sample.mp4'; vid.preload = 'auto'; vid.loop = true; vid.muted = true; vid.playsInline = true;
// a jump in the video (loop, seek, new file) clears the mask, so an old mask never sits on a new frame
let lastT = 0;
const newScene = () => { scene++; clearOv(); };
vid.addEventListener('seeking', newScene); vid.addEventListener('emptied', newScene);
vid.addEventListener('timeupdate', () => { if (vid.currentTime + 0.3 < lastT) newScene(); lastT = vid.currentTime; });
vid.addEventListener('ended', () => { if (running && !vid.loop) { stop(); status('Video finished. Press Start to run it again.'); $('#lv-tag').textContent = 'Finished'; } });

const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
worker.onmessage = ({ data }) => {
  if (data.type === 'progress') { badge.textContent = Math.min(99, Math.round(data.loaded / data.total * 100)) + '%';
    status(`Loading the camera model in the background: ${(data.loaded / 1e6).toFixed(0)} of ${(data.total / 1e6).toFixed(0)} MB`); }
  else if (data.type === 'ready') { ready = true; badge.textContent = 'ready'; btn.disabled = false; if (!running) status('Camera model ready. Press Start.'); }
  else if (data.type === 'result' || data.type === 'error') { const p = pending[data.id]; delete pending[data.id]; if (p) data.type === 'result' ? p.res(data.logits) : p.rej(new Error(data.message)); if (data.type === 'error' && !ready) { badge.textContent = 'offline'; status('Camera model could not load (' + data.message + '). The recorded run below still works.'); } }
};
const runModel = (buf) => new Promise((res, rej) => { const id = ++seq; pending[id] = { res, rej }; worker.postMessage({ type: 'run', id, buf, w: W, h: H, prompt: PROMPT }, [buf]); });

function dilate(m, k) {
  const r = k >> 1, t = new Uint8Array(W * H), o = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) { const row = y * W; let last = -1e9;
    for (let x = 0; x < W; x++) { if (m[row + x]) last = x; if (x - last <= r) t[row + x] = 1; }
    last = 1e9; for (let x = W - 1; x >= 0; x--) { if (m[row + x]) last = x; if (last - x <= r) t[row + x] = 1; } }
  for (let x = 0; x < W; x++) { let last = -1e9;
    for (let y = 0; y < H; y++) { if (t[y * W + x]) last = y; if (y - last <= r) o[y * W + x] = 1; }
    last = 1e9; for (let y = H - 1; y >= 0; y--) { if (t[y * W + x]) last = y; if (last - y <= r) o[y * W + x] = 1; } }
  return o;
}
const median = a => { if (!a.length) return NaN; const s = Float32Array.from(a).sort(); return s[s.length >> 1]; };

async function scoreFrame() {
  wctx.drawImage(vid, 0, 0, W, H);
  const img = wctx.getImageData(0, 0, W, H), px = img.data, lum = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) lum[i] = 0.299 * px[i * 4] + 0.587 * px[i * 4 + 1] + 0.114 * px[i * 4 + 2];
  const r = { t: vid.currentTime, scene, plume: 'none', area: 0, opacity: null, ringelmann: null, dark: false };
  r.frame = img;
  if (median(lum.subarray(0, (H >> 1) * W)) < NIGHT_LEVEL) { r.dark = true; return [r, null]; }
  const d = await runModel(px.buffer.slice(0));
  const pd = pctx.createImageData(352, 352);
  for (let i = 0; i < 352 * 352; i++) { const p = 255 / (1 + Math.exp(-d[i])); pd.data[i * 4] = pd.data[i * 4 + 1] = pd.data[i * 4 + 2] = p; pd.data[i * 4 + 3] = 255; }
  pctx.putImageData(pd, 0, 0); sctx.drawImage(pc, 0, 0, W, H);
  const pr = sctx.getImageData(0, 0, W, H).data, mask = new Uint8Array(W * H); let cnt = 0;
  for (let i = 0; i < W * H; i++) if (pr[i * 4] > THRESHOLD * 255) { mask[i] = 1; cnt++; }
  r.area = cnt / (W * H);
  if (r.area < MIN_AREA) return [r, mask];
  const k = Math.max(5, Math.round(0.04 * W)) | 1, near = dilate(mask, 5), far = dilate(mask, k), ring = [];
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
function clearOv() { clearTimeout(fadeT); const c = ov.getContext('2d'); c.clearRect(0, 0, ov.width, ov.height); }
function maskImage(c, r, mask, alpha) {
  const im = c.createImageData(W, H), [R, G, B] = COL[r.plume];
  for (let i = 0; i < W * H; i++) if (mask[i]) { im.data[i * 4] = R; im.data[i * 4 + 1] = G; im.data[i * 4 + 2] = B; im.data[i * 4 + 3] = alpha; }
  return im;
}
function paint(r, mask, frame) {
  // the exact frame the model judged, with its mask lined up
  if (snap) { const sx = snap.getContext('2d'); sx.putImageData(frame, 0, 0);
    if (mask && r.plume !== 'none') { const tmp = document.createElement('canvas'); tmp.width = W; tmp.height = H; tmp.getContext('2d').putImageData(maskImage(tmp.getContext('2d'), r, mask, 130), 0, 0); sx.drawImage(tmp, 0, 0); }
    snapLbl.textContent = `Frame the model judged, at ${r.t.toFixed(1)} s: ${r.dark ? 'too dark' : LAB[r.plume].toLowerCase()}`; }
  // on the live video: only if the video has not jumped and the frame is still recent, then fade out
  const c = ov.getContext('2d'); c.clearRect(0, 0, W, H); clearTimeout(fadeT);
  if (!mask || r.plume === 'none' || r.scene !== scene || Math.abs(vid.currentTime - r.t) > 1.0) return;
  c.putImageData(maskImage(c, r, mask, 105), 0, 0); ov.style.transition = 'none'; ov.style.opacity = 1;
  fadeT = setTimeout(() => { ov.style.transition = 'opacity .8s'; ov.style.opacity = 0; }, 900);
}
function report(r, ms) {
  log.push(r); if (log.length > 40) log.shift();
  $('#lv-tag').textContent = r.dark ? 'Too dark to judge (night)' : `${LAB[r.plume]}${r.ringelmann != null ? ' · darkness ' + r.ringelmann + ' of 5' : ''}`;
  const day = log.filter(x => !x.dark), dk = day.filter(x => x.plume === 'dark smoke');
  $('#lv-verdict').textContent = !day.length ? 'Waiting for daylight frames' : dk.length / day.length >= 0.2 ? 'Dark smoke seen' : day.some(x => x.plume === 'white plume' || x.plume === 'mixed') ? 'White or unclear plume' : 'No dark smoke';
  $('#lv-detail').textContent = `${log.length} readings · ${dk.length} with dark smoke · worst darkness ${Math.max(0, ...dk.map(x => x.ringelmann || 0))} of 5 · one check every ${(ms / 1000).toFixed(1)} s`;
  const s = $('#lv-ch'), w = s.clientWidth || 400, h = 110; s.setAttribute('viewBox', `0 0 ${w} ${h}`);
  const x = i => 28 + i * (w - 36) / 39, y = v => 6 + (h - 24) * (1 - v / 0.4);
  const grid = [0, 0.2, 0.4].map(v => `<line x1="28" x2="${w - 8}" y1="${y(v)}" y2="${y(v)}" stroke="rgba(60,60,67,.18)"/><text x="22" y="${y(v) + 4}" text-anchor="end">${v}</text>`).join('');
  const line = (k, c) => { let p = '', prev = false; log.forEach((q, i) => { const v = k === 'op' ? (q.plume === 'dark smoke' ? q.opacity : null) : (q.dark ? null : q.area); if (v == null) { prev = false; return; } p += `${prev ? 'L' : 'M'}${x(i).toFixed(1)} ${y(Math.min(v, 0.4)).toFixed(1)}`; prev = true; }); return `<path d="${p}" fill="none" stroke="${c}" stroke-width="2.2"/>`; };
  s.innerHTML = grid + line('area', '#8e8e93') + line('op', '#ff3b30');
}

async function loop(my) {
  while (running && my === runId) {
    if (vid.readyState >= 2 && !vid.paused && !vid.seeking) {
      const t0 = performance.now();
      try {
        const [r, m] = await scoreFrame();
        if (!running || my !== runId) break;           // stopped while the model was working: drop the result
        paint(r, m, r.frame); delete r.frame; report(r, performance.now() - t0); status('Checking live');
      } catch (e) { status('Error: ' + e.message); stop(); break; }
    }
    await new Promise(res => setTimeout(res, 100));
  }
}
function stop() { running = false; runId++; vid.pause(); clearOv(); btn.textContent = 'Start live check'; $('#lv-tag').textContent = 'Stopped'; status('Stopped'); }
btn.addEventListener('click', async () => {
  if (running) { stop(); return; }
  if (!ready) { status('The camera model is still loading. It will start as soon as it is ready.'); badge.textContent = badge.textContent || '…'; }
  running = true; const my = ++runId; log = []; btn.textContent = 'Stop';
  await vid.play().catch(() => {});
  while (!ready && running && my === runId) await new Promise(res => setTimeout(res, 300));
  if (running && my === runId) loop(my);
});
const fileIn = $('#lv-file'), srcLbl = $('#lv-src');
function setSource(url, name, loop) {
  const was = running; if (running) stop();
  vid.src = url; vid.loop = loop; custom = !loop; log = []; newScene();
  srcLbl.innerHTML = loop ? 'Playing the sample video' : `Playing your video: <b>${name.replace(/[<>&]/g, '')}</b> · <a href="#camera" id="lv-back">back to sample</a>`;
  const back = $('#lv-back'); if (back) back.addEventListener('click', e => { e.preventDefault(); setSource('live/sample.mp4', '', true); });
  vid.load(); if (was || !loop) btn.click();
}
fileIn.addEventListener('change', e => { const f = e.target.files[0]; if (!f) return; setSource(URL.createObjectURL(f), f.name, false); fileIn.value = ''; });
window.__drishtiLive = { log: () => log, isReady: () => ready };

// start loading the model as soon as the page opens
const startBg = () => { badge.textContent = '…'; worker.postMessage({ type: 'load' }); };
if (document.readyState === 'complete') setTimeout(startBg, 500); else addEventListener('load', () => setTimeout(startBg, 500));
