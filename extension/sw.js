// Sero — Local AI Image Detector
// Service worker: routes analysis requests to the offscreen inference document,
// caches results, tracks per-tab stats. No network use except the one-time
// model download performed by the setup flow.

const OFFSCREEN_URL = 'offscreen.html';

const DEFAULT_SETTINGS = {
  enabled: true,
  mode: 'badge+blur',
  threshold: 0.65,
  showRealBadges: true,
  minSize: 64
};

chrome.runtime.onInstalled.addListener(async (details) => {
  const { settings } = await chrome.storage.local.get('settings');
  if (!settings) await chrome.storage.local.set({ settings: DEFAULT_SETTINGS });
  if (details.reason === 'install') {
    // Open setup page; it verifies weights (packaged or cached) and
    // performs the one-time download if needed.
    chrome.tabs.create({ url: chrome.runtime.getURL('setup.html') });
  }
});

// ---------- offscreen document management ----------
let creatingOffscreen = null;

async function ensureOffscreen() {
  const contexts = await chrome.runtime.getContexts({
    contextTypes: ['OFFSCREEN_DOCUMENT'],
    documentUrls: [chrome.runtime.getURL(OFFSCREEN_URL)]
  });
  if (contexts.length > 0) { await waitForOffscreenReady(); return; }
  if (creatingOffscreen) { await creatingOffscreen; return; }
  creatingOffscreen = chrome.offscreen.createDocument({
    url: OFFSCREEN_URL,
    reasons: ['BLOBS', 'WORKERS'],
    justification: 'Runs local ONNX inference (WebGPU/WASM) to detect AI-generated images without sending data anywhere.'
  }).catch((e) => {
    // "Only a single offscreen document may be created" -> another path won the race
    if (!String(e).includes('single offscreen')) throw e;
  });
  try { await creatingOffscreen; } finally { creatingOffscreen = null; }
  await waitForOffscreenReady();
}

// The offscreen module (ONNX runtime import) takes a few seconds on first load;
// messages sent before its listener registers would be dropped.
async function waitForOffscreenReady() {
  for (let i = 0; i < 60; i++) {
    const r = await new Promise((resolve) => {
      chrome.runtime.sendMessage({ target: 'offscreen', t: 'ping' }, (resp) => {
        if (chrome.runtime.lastError) resolve(null);
        else resolve(resp);
      });
    });
    if (r && r.ok) return;
    await new Promise((res) => setTimeout(res, 250));
  }
}

function offscreenCall(msg, timeoutMs = 60000) {
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve({ ok: false, error: 'offscreen timeout' }), timeoutMs);
    chrome.runtime.sendMessage({ target: 'offscreen', ...msg }, (resp) => {
      clearTimeout(timer);
      if (chrome.runtime.lastError) resolve({ ok: false, error: chrome.runtime.lastError.message });
      else resolve(resp || { ok: false, error: 'no response from offscreen' });
    });
  });
}

// ---------- image fetching (SW has host permissions; offscreen is COEP-isolated) ----------
const MAX_IMAGE_BYTES = 40 * 1024 * 1024;
// base64 encodes 3 bytes per 4 chars; anything longer cannot be a legal image under the cap
const MAX_DATAURL_CHARS = Math.ceil(MAX_IMAGE_BYTES * 4 / 3) + 256;

async function fetchAsDataUrl(url) {
  if (url.startsWith('data:')) {
    if (url.length > MAX_DATAURL_CHARS) throw new Error('image too large');
    return url;
  }
  const resp = await fetch(url, { credentials: 'omit' });
  if (!resp.ok) throw new Error(`image fetch ${resp.status}`);
  const declared = Number(resp.headers.get('content-length'));
  if (declared > MAX_IMAGE_BYTES) {
    resp.body?.cancel().catch(() => {});
    throw new Error('image too large');
  }
  // Stream with a running cap so a lying/chunked response can't force a huge buffer.
  const reader = resp.body.getReader();
  const chunks = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > MAX_IMAGE_BYTES) {
      reader.cancel().catch(() => {});
      throw new Error('image too large');
    }
    chunks.push(value);
  }
  const bytes = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) { bytes.set(c, off); off += c.byteLength; }
  const mime = (resp.headers.get('content-type') || 'application/octet-stream').split(';')[0];
  let bin = '';
  const CHUNK = 0x8000;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + CHUNK));
  }
  return `data:${mime};base64,${btoa(bin)}`;
}

// ---------- result cache ----------
const cache = new Map(); // key -> result
const CACHE_MAX = 2000;

function cachePut(key, val) {
  if (cache.size >= CACHE_MAX) {
    const first = cache.keys().next().value;
    cache.delete(first);
  }
  cache.set(key, val);
}

// ---------- per-tab stats for the popup badge ----------
const tabStats = new Map(); // tabId -> Map(frameId -> {analyzed, flagged})

function updateBadge(tabId) {
  let n = 0;
  const frames = tabStats.get(tabId);
  if (frames) for (const s of frames.values()) n += s.flagged;
  chrome.action.setBadgeText({ tabId, text: n > 0 ? String(n) : '' }).catch(() => {});
  chrome.action.setBadgeBackgroundColor({ tabId, color: '#c42032' }).catch(() => {});
}

chrome.tabs.onRemoved.addListener((tabId) => tabStats.delete(tabId));

// ---------- message routing ----------
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || msg.target === 'offscreen') return false; // let offscreen handle its own

  if (msg.t === 'analyze') {
    const key = msg.key || msg.url;
    const hit = key && cache.get(key);
    if (hit) { sendResponse({ ...hit, cached: true }); return false; }
    (async () => {
      try {
        if (msg.dataUrl && msg.dataUrl.length > MAX_DATAURL_CHARS) throw new Error('image too large');
        const dataUrl = msg.dataUrl || await fetchAsDataUrl(msg.url);
        await ensureOffscreen();
        // generous timeout: the first analyze also pays the engine cold start
        // (223 MB of weights + wasm compile), which can exceed a minute on a
        // slow disk — timing out would strand early images as errors
        const resp = await offscreenCall({ t: 'analyze', dataUrl, key }, 180000);
        if (resp && resp.ok && key) cachePut(key, resp);
        sendResponse(resp);
      } catch (e) {
        sendResponse({ ok: false, error: String(e) });
      }
    })();
    return true;
  }

  if (msg.t === 'pageStats' && sender.tab) {
    // content runs in every frame; keep per-frame stats so an iframe's report
    // doesn't clobber the main document's count
    let frames = tabStats.get(sender.tab.id);
    if (!frames) { frames = new Map(); tabStats.set(sender.tab.id, frames); }
    frames.set(sender.frameId ?? 0, { analyzed: msg.stats.analyzed, flagged: msg.stats.flagged });
    updateBadge(sender.tab.id);
    sendResponse({ ok: true });
    return false;
  }

  if (msg.t === 'engineStatus') {
    (async () => {
      try {
        await ensureOffscreen();
        sendResponse(await offscreenCall({ t: 'status' }, 15000));
      } catch (e) {
        sendResponse({ ok: false, error: String(e) });
      }
    })();
    return true;
  }

  if (msg.t === 'ensureModels') {
    (async () => {
      try {
        await ensureOffscreen();
        sendResponse(await offscreenCall({ t: 'ensureModels' }, 600000));
      } catch (e) {
        sendResponse({ ok: false, error: String(e) });
      }
    })();
    return true;
  }

  return false;
});
