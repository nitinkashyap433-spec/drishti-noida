// Runs the CLIPSeg smoke model in a background thread, so the video keeps playing smoothly.
import { AutoTokenizer, AutoProcessor, CLIPSegForImageSegmentation, RawImage, env } from './transformers.min.js';
env.allowLocalModels = false;
const ID = 'Xenova/clipseg-rd64-refined';
let tok, proc, model, loading = null;

function load() {
  if (!loading) loading = (async () => {
    const seen = {};
    const cb = p => {
      if (p.status === 'progress' && p.total) {
        seen[p.file] = [p.loaded, p.total];
        const a = Object.values(seen).reduce((s, v) => s + v[0], 0), b = Object.values(seen).reduce((s, v) => s + v[1], 0);
        postMessage({ type: 'progress', loaded: a, total: b });
      }
    };
    tok = await AutoTokenizer.from_pretrained(ID, { progress_callback: cb });
    proc = await AutoProcessor.from_pretrained(ID, { progress_callback: cb });
    model = await CLIPSegForImageSegmentation.from_pretrained(ID, { dtype: 'q8', device: 'wasm', progress_callback: cb });
    const blank = new RawImage(new Uint8ClampedArray(64 * 64 * 3).fill(128), 64, 64, 3);
    await model({ ...tok(['smoke'], { padding: true, truncation: true }), ...(await proc(blank)) });
  })();
  return loading;
}

onmessage = async ({ data }) => {
  try {
    if (data.type === 'load') { await load(); postMessage({ type: 'ready' }); }
    else if (data.type === 'run') {
      await load();
      const image = new RawImage(new Uint8ClampedArray(data.buf), data.w, data.h, 4).rgb();
      const { logits } = await model({ ...tok([data.prompt], { padding: true, truncation: true }), ...(await proc(image)) });
      const out = new Float32Array(logits.data);
      postMessage({ type: 'result', id: data.id, logits: out }, [out.buffer]);
    }
  } catch (e) { loading = null; postMessage({ type: 'error', id: data.id, message: e.message || String(e) }); }
};
