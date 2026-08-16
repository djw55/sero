// Sero — offscreen inference engine.
// Loads ONNX classifier(s) via onnxruntime-web (WebGPU when available, WASM
// otherwise), fetches image bytes, and produces a calibrated P(AI) per image.
// Everything runs on-device.
import * as ort from './vendor/ort/ort.all.bundle.min.mjs';

self.addEventListener('error', (e) => console.error('[sero offscreen] onerror', e.message, e.filename, e.lineno));
self.addEventListener('unhandledrejection', (e) => console.error('[sero offscreen] unhandledrejection', String(e.reason)));

const Engine = {
  ready: null,          // Promise resolved when sessions are loaded
  models: [],           // [{ spec, session }]
  backend: 'wasm',
  stats: { loadMs: 0, images: 0, emaMs: 0, errors: 0 },
  manifest: null
};

function logit(p) {
  const q = Math.min(Math.max(p, 1e-6), 1 - 1e-6);
  return Math.log(q / (1 - q));
}
function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

function softmax(arr) {
  const mx = Math.max(...arr);
  const ex = arr.map((v) => Math.exp(v - mx));
  const s = ex.reduce((a, b) => a + b, 0);
  return ex.map((v) => v / s);
}

async function loadManifest() {
  const r = await fetch(chrome.runtime.getURL('models/manifest.json'));
  return await r.json();
}

async function createSession(buf, spec) {
  const opts = { graphOptimizationLevel: 'all' };
  // int8 dynamic-quantized graphs execute incorrectly on the WebGPU EP
  // (constant logits) — run those on WASM (SIMD, threaded when isolated).
  const wantWebgpu = spec.variant !== 'int8' && navigator.gpu;
  if (wantWebgpu) {
    try {
      const s = await ort.InferenceSession.create(buf, { ...opts, executionProviders: ['webgpu'] });
      return { session: s, backend: 'webgpu' };
    } catch (e) {
      console.warn('[sero] webgpu EP failed, falling back to wasm:', e);
    }
  }
  const s = await ort.InferenceSession.create(buf, { ...opts, executionProviders: ['wasm'] });
  return { session: s, backend: 'wasm' };
}

async function init(onProgress) {
  const t0 = performance.now();
  ort.env.wasm.wasmPaths = chrome.runtime.getURL('vendor/ort/');
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 1) : 1;
  Engine.manifest = await loadManifest();

  const models = [];
  for (const spec of Engine.manifest.models) {
    if (spec.disabled) continue;
    const { buf, from } = await SeroModelDB.getModelBytes(spec, onProgress);
    const { session, backend } = await createSession(buf, spec);
    Engine.backend = backend;
    models.push({ spec, session, from });
    console.log(`[sero] loaded ${spec.key} (${from}, ${backend})`);
  }
  if (!models.length) throw new Error('no models available');
  Engine.models = models;
  Engine.stats.loadMs = Math.round(performance.now() - t0);
}

function ensureInit(onProgress) {
  if (!Engine.ready) {
    Engine.ready = init(onProgress).catch((e) => {
      Engine.ready = null; // allow retry (e.g. after setup download)
      throw e;
    });
  }
  return Engine.ready;
}

// ---------- fetching ----------
async function getImageBlob(msg) {
  if (!msg.dataUrl) throw new Error('no image data');
  const r = await fetch(msg.dataUrl);
  return await r.blob();
}

// ---------- inference ----------
async function runModel(m, bitmap) {
  const spec = m.spec;
  const data = SeroPreprocess.toTensor(bitmap, spec);
  const tensor = new ort.Tensor('float32', data, [1, 3, spec.height, spec.width]);
  const out = await m.session.run({ [spec.inputName || 'pixel_values']: tensor });
  const logits = out[Object.keys(out)[0]].data;
  let pAI;
  if (spec.output === 'single-logit') {
    pAI = sigmoid(Number(logits[0])); // one raw logit, positive = AI
  } else {
    const probs = softmax(Array.from(logits));
    pAI = (spec.aiIndex != null)
      ? probs[spec.aiIndex]
      : 1 - probs[spec.realIndex ?? 1]; // multi-class: everything except "real" is AI
  }
  // per-model calibration on the logit scale: z' = a*z + b
  const cal = spec.calib || { a: 1, b: 0 };
  const calibrated = sigmoid((cal.a ?? 1) * logit(pAI) + (cal.b ?? 0));
  // both are reported: refitting the fusion against calibrated scores and then
  // installing the result as a replacement silently drops the calibration that
  // was in effect when the scores were captured, so fits must use `raw`.
  return { raw: pAI, calibrated };
}

async function analyzeBytes(bytes, blob) {
  const meta = SeroMetadata.scan(bytes);
  // a generator marker (C2PA / XMP / SD PNG chunks) is decisive on its own —
  // skip inference entirely
  if (meta.aiMarker) {
    return { prob: 0.98, via: `metadata:${meta.aiMarker}`, perModel: {}, perModelRaw: {} };
  }
  const bitmap = await SeroPreprocess.decode(blob);
  try {
    // ort-web's wasm core rejects overlapping run() calls even across
    // sessions ("Session already started"), so members run sequentially
    let zsum = 0, wsum = 0;
    const perModel = {};
    const perModelRaw = {};
    for (const m of Engine.models) {
      const { raw, calibrated } = await runModel(m, bitmap);
      perModel[m.spec.key] = calibrated;
      perModelRaw[m.spec.key] = raw;
      const w = m.spec.weight ?? 1;
      zsum += w * logit(calibrated);
      wsum += w;
    }
    let prob = sigmoid(zsum / (wsum || 1));

    let via = 'model';
    if (meta.cameraExif && prob < 0.9) {
      // genuine camera EXIF is a real-lean prior
      prob = sigmoid(logit(prob) - 1.0);
      via = 'model+exif';
    }
    return { prob, via, perModel, perModelRaw };
  } finally {
    bitmap.close();
  }
}

// serialize inference to keep the engine responsive and memory bounded
let chain = Promise.resolve();

function enqueue(fn) {
  const p = chain.then(fn, fn);
  chain = p.catch(() => {});
  return p;
}

async function handleAnalyze(msg) {
  await ensureInit();
  const t0 = performance.now();
  const blob = await getImageBlob(msg);
  const bytes = new Uint8Array(await blob.arrayBuffer());
  const { prob, via, perModel, perModelRaw } = await enqueue(() => analyzeBytes(bytes, blob));
  const ms = Math.round(performance.now() - t0);
  Engine.stats.images++;
  Engine.stats.emaMs = Engine.stats.emaMs ? 0.9 * Engine.stats.emaMs + 0.1 * ms : ms;
  return { ok: true, prob, via, perModel, perModelRaw, ms };
}

// ---------- messaging ----------
chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || msg.target !== 'offscreen') return false;

  if (msg.t === 'ping') {
    sendResponse({ ok: true });
    return false;
  }

  if (msg.t === 'analyze') {
    handleAnalyze(msg)
      .then(sendResponse)
      .catch((e) => {
        Engine.stats.errors++;
        sendResponse({ ok: false, error: String(e && e.message || e) });
      });
    return true;
  }

  if (msg.t === 'status') {
    (async () => {
      const models = [];
      let manifest = Engine.manifest;
      try { manifest = manifest || await loadManifest(); } catch {}
      for (const spec of (manifest?.models || [])) {
        if (spec.disabled) continue;
        models.push({ key: spec.key, availability: await SeroModelDB.availability(spec) });
      }
      sendResponse({
        ok: true,
        loaded: Engine.models.length > 0,
        backend: Engine.backend,
        stats: Engine.stats,
        models,
        webgpu: !!navigator.gpu
      });
    })();
    return true;
  }

  if (msg.t === 'ensureModels') {
    ensureInit((p) => {
      chrome.runtime.sendMessage({ t: 'downloadProgress', ...p }).catch?.(() => {});
    })
      .then(() => sendResponse({ ok: true, backend: Engine.backend, loadMs: Engine.stats.loadMs }))
      .catch((e) => sendResponse({ ok: false, error: String(e && e.message || e) }));
    return true;
  }

  return false;
});

// debug/introspection handle
globalThis.__sero = { Engine, ensureInit, handleAnalyze, ort };
