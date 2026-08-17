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
  stats: { loadMs: 0, images: 0, emaMs: 0, errors: 0, modelErrors: 0 },
  manifest: null,
  failedModels: [],     // members that failed to load — the rest keep working
  wsumExpected: 0       // total weight of enabled members; failed ones abstain at logit 0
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

  const enabled = Engine.manifest.models.filter((s) => !s.disabled);
  Engine.wsumExpected = enabled.reduce((acc, s) => acc + (s.weight ?? 1), 0);

  const models = [];
  const failed = [];
  for (const spec of enabled) {
    // one model failing must not disable the whole detector: retry once, then
    // continue with the survivors — a missing member abstains in the fusion
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const { buf, from } = await SeroModelDB.getModelBytes(spec, onProgress);
        const { session, backend } = await createSession(buf, spec);
        Engine.backend = backend;
        models.push({ spec, session, from });
        console.log(`[sero] loaded ${spec.key} (${from}, ${backend})`);
        break;
      } catch (e) {
        if (attempt === 1) {
          console.error(`[sero] model ${spec.key} failed to load, continuing without it:`, e);
          failed.push(spec.key);
        }
      }
    }
  }
  if (!models.length) throw new Error('no models available');
  Engine.models = models;
  Engine.failedModels = failed;
  Engine.stats.loadMs = Math.round(performance.now() - t0);
  // warm the C2PA verifier in the background so the first signed image does
  // not stall the (serialized) analysis queue behind a multi-second SDK boot
  void c2paSdk();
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

// ---------- C2PA provenance verification ----------
// A byte-level marker scan can be spoofed by writing "trainedAlgorithmicMedia"
// into any file's metadata, and it cannot tell a signed camera capture from a
// signed generative render. This verifies the manifest cryptographically with
// the Content Authenticity Initiative's own library, entirely on-device: no
// network, no trust-list fetch. Any failure falls through to the classifiers.
const C2PA = { ready: null, sdk: null, failed: false };

// IPTC digitalSourceType values. Only the *trained*-model ones mean
// "AI-generated": plain `algorithmicMedia` denotes procedural output (a
// gradient, a chart, a CGI render), which is not what this detector reports,
// so it is deliberately absent here.
const AI_SOURCE_TYPES = ['trainedalgorithmicmedia', 'compositewithtrainedalgorithmicmedia'];
const CAPTURE_SOURCE_TYPES = ['digitalcapture', 'negativefilm', 'positivefilm'];

async function c2paSdk() {
  if (C2PA.failed) return null;
  if (!C2PA.ready) {
    C2PA.ready = (async () => {
      const mod = await import('./vendor/c2pa/c2pa.esm.min.js');
      return await mod.createC2pa({
        wasmSrc: chrome.runtime.getURL('vendor/c2pa/toolkit_bg.wasm'),
        workerSrc: chrome.runtime.getURL('vendor/c2pa/c2pa.worker.min.js'),
        // The SDK fetches cloud-stored manifests and OCSP responses by
        // DEFAULT. Both are network calls, which this extension does not make
        // after setup — every one of these must stay false.
        fetchRemoteManifests: false,
        settings: {
          verify: { remoteManifestFetch: false, ocspFetch: false }
        }
      });
    })().catch((e) => {
      console.warn('[sero] c2pa init failed, provenance verification disabled:', e);
      C2PA.failed = true;
      return null;
    });
  }
  C2PA.sdk = await C2PA.ready;
  return C2PA.sdk;
}

/**
 * @returns {Promise<null | {verdict: 'ai'|'capture', generator: string}>}
 *   null when there is no valid manifest, or when validation reports errors —
 *   an unverifiable manifest is treated as absent rather than as evidence.
 */
async function verifyC2pa(blob) {
  const sdk = await c2paSdk();
  if (!sdk) return null;
  try {
    const { manifestStore } = await sdk.read(blob);
    if (!manifestStore || !manifestStore.activeManifest) return null;
    // Signature/hash failures mean the bytes do not match what was signed.
    const errors = (manifestStore.validationStatus || []).filter((s) => s.code && !/^info/i.test(s.code));
    if (errors.length) return null;

    const active = manifestStore.activeManifest;
    const generator = String(active.claimGenerator || '').split('(')[0].trim();
    const assertions = active.assertions?.data || active.assertions || [];
    // Collect every digitalSourceType in the manifest. A generative claim wins
    // over a capture claim regardless of order — otherwise a later benign
    // action (e.g. "resized") would clobber the created-as-AI declaration.
    const sourceTypes = [];
    for (const a of assertions) {
      const label = String(a.label || '').toLowerCase();
      if (label.includes('depthmap') || label.includes('exif')) continue;
      if (label.includes('actions')) {
        for (const action of (a.data?.actions || [])) {
          const dst = String(action.digitalSourceType || '').toLowerCase();
          if (dst) sourceTypes.push(dst);
        }
      }
      const dst = String(a.data?.digitalSourceType || '').toLowerCase();
      if (dst) sourceTypes.push(dst);
    }
    if (sourceTypes.some((s) => AI_SOURCE_TYPES.some((t) => s.includes(t)))) return { verdict: 'ai', generator };
    if (sourceTypes.some((s) => CAPTURE_SOURCE_TYPES.some((t) => s.includes(t)))) return { verdict: 'capture', generator };
    return null;
  } catch (e) {
    console.warn('[sero] c2pa read failed:', e);
    return null;
  }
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

// Byte markers that come from the C2PA manifest itself. When a manifest is
// present but does not verify, these must be ignored — an unverifiable
// manifest is treated as absent, never as evidence (see README table).
const C2PA_DERIVED_MARKERS = ['c2pa-genai', 'trainedalgorithmicmedia', 'compositewithtrainedalgorithmicmedia'];

async function analyzeBytes(bytes, blob) {
  const meta = SeroMetadata.scan(bytes);

  // Verified provenance, with a deliberate asymmetry. A signed generative
  // claim is decisive: nobody forges a manifest to accuse their own image of
  // being AI. A signed *capture* claim is only a prior, because without a
  // trust list a signature proves internal consistency, not signer identity —
  // so a self-signed "shot on a camera" claim could otherwise launder a
  // generated image straight past the classifiers.
  let capture = null;
  let unverifiedManifest = false;
  if (meta.c2pa) {
    const verified = await verifyC2pa(blob);
    if (verified?.verdict === 'ai') {
      return { prob: 0.99, via: `c2pa:${verified.generator || 'generative'}`, perModel: {}, perModelRaw: {} };
    }
    if (verified?.verdict === 'capture') capture = verified;
    // The manifest either failed verification or made no generative claim.
    // Either way the manifest's own strings are not evidence: the verified
    // result (or its absence) supersedes the byte scan of the same bytes.
    if (meta.aiMarker && C2PA_DERIVED_MARKERS.includes(meta.aiMarker)) {
      meta.aiMarker = null;
      unverifiedManifest = !verified;
    }
  }

  // Unsigned generator metadata (SD/ComfyUI PNG chunks, XMP tags). Strong but
  // forgeable, so it stops short of the certainty a verified manifest earns.
  if (meta.aiMarker) {
    return { prob: 0.98, via: `metadata:${meta.aiMarker}`, perModel: {}, perModelRaw: {} };
  }
  const bitmap = await SeroPreprocess.decode(blob);
  try {
    // ort-web's wasm core rejects overlapping run() calls even across
    // sessions ("Session already started"), so members run sequentially
    const perModel = {};
    const perModelRaw = {};
    let zsum = Engine.manifest.fusionBias || 0;
    let ran = 0;
    for (const m of Engine.models) {
      try {
        const { raw, calibrated } = await runModel(m, bitmap);
        perModel[m.spec.key] = calibrated;
        perModelRaw[m.spec.key] = raw;
        zsum += (m.spec.weight ?? 1) * logit(calibrated);
        ran++;
      } catch (e) {
        // one member erroring must not lose the image: it abstains (logit 0)
        Engine.stats.modelErrors++;
        console.warn(`[sero] ${m.spec.key} inference failed, member abstains:`, e);
      }
    }
    if (!ran) throw new Error('all ensemble members failed');
    // denominator is the weight the fusion was fitted for, so a missing or
    // failed member abstains at logit 0 instead of rescaling the others
    let prob = sigmoid(zsum / (Engine.wsumExpected || ran));

    let via = 'model';
    if (capture && prob < 0.9) {
      // signed capture claim: a stronger real-lean prior than bare EXIF, but
      // still only a prior — see the asymmetry note above. Guarded like the
      // EXIF prior so a self-signed manifest cannot flip a confident AI call.
      prob = sigmoid(logit(prob) - 1.5);
      via = `model+c2pa-capture:${capture.generator || 'camera'}`;
    } else if (meta.cameraExif && prob < 0.9) {
      // genuine camera EXIF is a real-lean prior
      prob = sigmoid(logit(prob) - 1.0);
      via = 'model+exif';
    } else if (unverifiedManifest) {
      via = 'model+c2pa-unverified';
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
        failedModels: Engine.failedModels,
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
