// Sero — Local AI Image Detector
// Content script: discovers images, requests on-device analysis, renders badges/blur.
// Analyzes every eligible image on the page (viewport-first priority) so results
// don't depend on tab visibility or scrolling.
(() => {
  'use strict';

  const MIN_DIM_DEFAULT = 64; // skip icons/spacers
  const state = {
    settings: {
      enabled: true,
      mode: 'badge+blur',      // 'badge' | 'badge+blur'
      threshold: 0.65,          // AI confidence at/above which an image is flagged
      showRealBadges: true,     // show badge on images judged real too
      minSize: MIN_DIM_DEFAULT
    },
    // img element -> { status: 'waiting'|'queued'|'pending'|'done'|'error', prob, badge }
    tracked: new Map(),
    inFlight: 0,
    booted: false,
    pageStats: { analyzed: 0, flagged: 0 }
  };

  let overlayRoot = null;
  function getOverlayRoot() {
    if (overlayRoot && overlayRoot.isConnected) return overlayRoot;
    overlayRoot = document.createElement('div');
    overlayRoot.id = 'sero-overlay-root';
    overlayRoot.setAttribute('aria-hidden', 'true');
    document.documentElement.appendChild(overlayRoot);
    return overlayRoot;
  }

  // ---------- messaging ----------
  function analyzeRequest(payload) {
    return new Promise((resolve) => {
      try {
        chrome.runtime.sendMessage({ t: 'analyze', ...payload }, (resp) => {
          if (chrome.runtime.lastError) resolve({ ok: false, error: chrome.runtime.lastError.message });
          else resolve(resp || { ok: false, error: 'no response' });
        });
      } catch (e) {
        resolve({ ok: false, error: String(e) });
      }
    });
  }

  function reportStats() {
    try {
      chrome.runtime.sendMessage({
        t: 'pageStats',
        stats: { ...state.pageStats, url: location.href }
      }, () => void chrome.runtime.lastError);
    } catch { /* extension reloaded */ }
  }

  // ---------- image eligibility ----------
  const SVG_RE = /\.svg([./?#]|$)/i;

  function eligible(img) {
    if (!(img instanceof HTMLImageElement)) return false;
    if (!img.complete || !img.currentSrc) return false;
    if (SVG_RE.test(img.currentSrc)) return false; // vector art is out of the detector's domain
    const w = img.naturalWidth, h = img.naturalHeight;
    if (!w || !h) return false;
    const m = state.settings.minSize;
    if (Math.min(w, h) < m) return false;
    // skip images rendered tiny (icons); images not laid out (r=0) still count
    const r = img.getBoundingClientRect();
    if (r.width > 0 && r.height > 0 && Math.min(r.width, r.height) < 24) return false;
    return true;
  }

  // Extract pixels locally for blob:/data:/file: sources the offscreen page can't fetch.
  function extractDataUrl(img) {
    try {
      const MAX = 768;
      const w = img.naturalWidth, h = img.naturalHeight;
      const scale = Math.min(1, MAX / Math.max(w, h));
      const cw = Math.max(1, Math.round(w * scale)), ch = Math.max(1, Math.round(h * scale));
      const c = document.createElement('canvas');
      c.width = cw; c.height = ch;
      const ctx = c.getContext('2d', { willReadFrequently: false });
      ctx.drawImage(img, 0, 0, cw, ch);
      return c.toDataURL('image/png'); // throws if canvas is tainted
    } catch {
      return null;
    }
  }

  // ---------- badges ----------
  function fmtPct(x) { return `${Math.round(x * 100)}%`; }

  function ensureBadge(img, entry) {
    if (entry.badge && entry.badge.isConnected) return entry.badge;
    const b = document.createElement('div');
    b.className = 'sero-badge sero-pending';
    b.textContent = 'checking…';
    b.addEventListener('click', (ev) => {
      ev.stopPropagation(); ev.preventDefault();
      if (img.classList.contains('sero-blurred')) {
        img.classList.remove('sero-blurred');
        img.classList.add('sero-revealed');
        b.classList.add('sero-badge-revealed');
      } else if (img.classList.contains('sero-revealed')) {
        img.classList.add('sero-blurred');
        img.classList.remove('sero-revealed');
        b.classList.remove('sero-badge-revealed');
      }
    }, true);
    getOverlayRoot().appendChild(b);
    entry.badge = b;
    positionBadge(img, b);
    return b;
  }

  function positionBadge(img, badge) {
    const r = img.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) { badge.style.display = 'none'; return; }
    badge.style.display = '';
    badge.style.left = `${r.left + window.scrollX + 4}px`;
    badge.style.top = `${r.top + window.scrollY + 4}px`;
  }

  let repositionScheduled = false;
  function repositionAll() {
    repositionScheduled = false;
    for (const [img, entry] of state.tracked) {
      if (entry.badge) {
        if (!img.isConnected) { entry.badge.remove(); continue; }
        positionBadge(img, entry.badge);
      }
    }
  }
  function scheduleReposition() {
    if (repositionScheduled) return;
    repositionScheduled = true;
    if (document.visibilityState === 'visible') requestAnimationFrame(repositionAll);
    else setTimeout(repositionAll, 100); // rAF is throttled in hidden tabs
  }

  // Idempotent: safe to call again after a threshold/mode/badge setting change.
  function renderResult(img, entry) {
    const { prob } = entry;                    // prob = P(AI-generated)
    const isAI = prob >= state.settings.threshold;

    // machine-readable output on the element itself
    img.dataset.seroAiProb = prob.toFixed(4);
    img.dataset.seroVerdict = isAI ? 'ai' : 'real';

    const badge = ensureBadge(img, entry);
    badge.classList.remove('sero-pending', 'sero-ai', 'sero-real');
    badge.style.display = '';
    if (isAI) {
      badge.classList.add('sero-ai');
      badge.textContent = `AI ${fmtPct(prob)}`;
      badge.title = `Sero: likely AI-generated (confidence ${fmtPct(prob)}). Click to toggle blur.`;
      const blur = state.settings.mode === 'badge+blur' && !img.classList.contains('sero-revealed');
      img.classList.toggle('sero-blurred', blur);
    } else {
      badge.classList.add('sero-real');
      badge.textContent = `Real ${fmtPct(1 - prob)}`;
      badge.title = `Sero: likely real (AI confidence ${fmtPct(prob)}).`;
      img.classList.remove('sero-blurred', 'sero-revealed');
      badge.classList.remove('sero-badge-revealed');
      if (!state.settings.showRealBadges) badge.style.display = 'none';
    }
    positionBadge(img, badge);
  }

  function recomputeStats() {
    let analyzed = 0, flagged = 0;
    for (const entry of state.tracked.values()) {
      if (entry.status !== 'done') continue;
      analyzed++;
      if (entry.prob >= state.settings.threshold) flagged++;
    }
    state.pageStats = { analyzed, flagged };
    reportStats();
  }

  // ---------- analysis pipeline ----------
  const queue = [];
  const MAX_CONCURRENT = 3;

  function pump() {
    while (state.inFlight < MAX_CONCURRENT && queue.length) {
      const img = queue.shift();
      const entry = state.tracked.get(img);
      if (!entry || entry.status !== 'queued') continue;
      entry.status = 'pending';
      state.inFlight++;
      processImage(img, entry).finally(() => {
        state.inFlight--;
        pump();
      });
    }
  }

  // Small thumbnails inflate AI scores (downscale/sharpen artifacts), so analyze
  // the largest srcset candidate the page offers rather than the rendered source.
  function bestAnalysisSrc(img) {
    let bestW = null, bestX = null;
    for (const cand of (img.srcset || '').split(',')) {
      const [u, d] = cand.trim().split(/\s+/);
      if (!u) continue;
      const m = d && d.match(/^([\d.]+)([wx])$/);
      const n = m ? parseFloat(m[1]) : 1;
      const slot = m && m[2] === 'w' ? 'w' : 'x';
      const best = slot === 'w' ? bestW : bestX;
      if (!best || n > best.n) {
        try {
          const abs = new URL(u, img.baseURI).href;
          if (slot === 'w') bestW = { n, url: abs }; else bestX = { n, url: abs };
        } catch { /* malformed candidate */ }
      }
    }
    return (bestW || bestX)?.url || img.currentSrc;
  }

  async function processImage(img, entry) {
    const src = img.currentSrc;
    entry.analyzedSrc = src;
    // key by the rendered source so the cache hits across the fallback chain
    const payload = { url: bestAnalysisSrc(img), key: src, pageUrl: location.href };
    const scheme = payload.url.split(':', 1)[0].toLowerCase();
    if (scheme === 'blob' || scheme === 'data' || scheme === 'file' || scheme === 'filesystem') {
      const dataUrl = extractDataUrl(img);
      if (dataUrl) { payload.dataUrl = dataUrl; delete payload.url; }
    }
    ensureBadge(img, entry);
    let resp = await analyzeRequest(payload);
    // the element may have been reset (src swap) while we were waiting
    if (state.tracked.get(img) !== entry) return;
    if (!img.isConnected) { entry.badge?.remove(); state.tracked.delete(img); return; }
    // the largest srcset candidate can fail (404, too large) where the
    // rendered source is fine — fall back to what the page actually shows
    if (!(resp && resp.ok) && payload.url && payload.url !== src) {
      resp = await analyzeRequest({ url: src, key: src, pageUrl: location.href });
      if (state.tracked.get(img) !== entry) return;
      if (!img.isConnected) { entry.badge?.remove(); state.tracked.delete(img); return; }
    }
    if (resp && resp.ok && typeof resp.prob === 'number') {
      entry.status = 'done';
      entry.prob = resp.prob;
      renderResult(img, entry);
      recomputeStats();
    } else {
      // one canvas-based retry for fetch failures on http(s) images
      if (!payload.dataUrl && !entry.retried) {
        entry.retried = true;
        const dataUrl = extractDataUrl(img);
        if (dataUrl) {
          const r2 = await analyzeRequest({ dataUrl, key: src, pageUrl: location.href });
          if (state.tracked.get(img) !== entry) return;
          if (r2 && r2.ok && typeof r2.prob === 'number') {
            entry.status = 'done';
            entry.prob = r2.prob;
            renderResult(img, entry);
            recomputeStats();
            return;
          }
        }
      }
      entry.status = 'error';
      entry.errorAt = Date.now();
      img.dataset.seroError = (resp && resp.error) || 'analysis failed';
      if (entry.badge) { entry.badge.remove(); entry.badge = null; }
    }
  }

  // Fully reset an element whose displayed source no longer matches what was
  // analyzed, then track it again from scratch.
  function resetAndRetrack(img) {
    const entry = state.tracked.get(img);
    if (entry) {
      entry.badge?.remove();
      delete img.dataset.seroAiProb;
      delete img.dataset.seroVerdict;
      delete img.dataset.seroError;
      img.classList.remove('sero-blurred', 'sero-revealed');
      state.tracked.delete(img);
    }
    track(img);
    recomputeStats();
  }

  function srcChanged(img) {
    const entry = state.tracked.get(img);
    return !!(entry && entry.analyzedSrc && entry.analyzedSrc !== img.currentSrc);
  }

  function maybeQueue(img) {
    const entry = state.tracked.get(img);
    if (!entry || entry.status !== 'waiting') return;
    if (!eligible(img)) return;
    entry.status = 'queued';
    ensureBadge(img, entry); // immediate "checking…" feedback while waiting in queue
    queue.push(img);
    pump();
  }

  function track(img) {
    if (state.tracked.has(img)) return;
    state.tracked.set(img, { status: 'waiting' });
    if (img.complete) maybeQueue(img);
    else {
      img.addEventListener('load', () => maybeQueue(img), { once: true });
      img.addEventListener('error', () => { state.tracked.delete(img); }, { once: true });
    }
  }

  function scanAll() {
    // viewport-first priority: sort by distance from current viewport
    const imgs = [...document.images];
    const vh = window.innerHeight || 800;
    imgs.sort((a, b) => {
      const ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
      const da = (ra.bottom >= 0 && ra.top <= vh) ? 0 : Math.abs(ra.top - vh / 2);
      const db = (rb.bottom >= 0 && rb.top <= vh) ? 0 : Math.abs(rb.top - vh / 2);
      return da - db;
    });
    for (const img of imgs) track(img);
  }

  const mo = new MutationObserver((muts) => {
    for (const m of muts) {
      for (const n of m.addedNodes) {
        if (n instanceof HTMLImageElement) track(n);
        else if (n instanceof Element) {
          for (const img of n.querySelectorAll('img')) track(img);
        }
      }
      if (m.type === 'attributes' && m.target instanceof HTMLImageElement) {
        const img = m.target;
        // currentSrc is updated by a queued microtask after src/srcset changes,
        // so compare on a fresh task, and again on load for network-fetched swaps
        setTimeout(() => { if (srcChanged(img)) resetAndRetrack(img); }, 0);
        img.addEventListener('load', () => { if (srcChanged(img)) resetAndRetrack(img); }, { once: true });
      }
    }
    scheduleReposition();
  });

  function teardown() {
    for (const [img, entry] of state.tracked) {
      entry.badge?.remove();
      img.classList.remove('sero-blurred', 'sero-revealed');
      delete img.dataset.seroAiProb;
      delete img.dataset.seroVerdict;
    }
    state.tracked.clear();
    queue.length = 0;
  }

  // ---------- settings ----------
  function applySettings(s) {
    Object.assign(state.settings, s || {});
    if (!state.settings.enabled) { teardown(); recomputeStats(); return; }
    if (!state.booted) return;
    // re-render completed results so threshold/blur/badge changes take effect
    for (const [img, entry] of state.tracked) {
      if (entry.status === 'done' && img.isConnected) renderResult(img, entry);
    }
    recomputeStats();
    scanAll();
  }

  chrome.storage.onChanged.addListener((changes, area) => {
    if (area === 'local' && changes.settings) applySettings(changes.settings.newValue);
  });

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg && msg.t === 'getPageStats') {
      sendResponse({ ...state.pageStats, url: location.href });
    }
    return false;
  });

  window.addEventListener('resize', scheduleReposition, { passive: true });
  window.addEventListener('scroll', scheduleReposition, { passive: true, capture: true });

  // periodic sweep: catches lazy-loaded/src-swapped images the observers missed
  setInterval(() => {
    if (!state.settings.enabled || !state.booted) return;
    for (const img of document.images) {
      if (!state.tracked.has(img)) { track(img); continue; }
      const entry = state.tracked.get(img);
      if (entry.status === 'waiting') maybeQueue(img);
      // safety net: completed entries whose displayed source has since changed
      else if ((entry.status === 'done' || entry.status === 'error') && srcChanged(img)) {
        resetAndRetrack(img);
      }
      // errored images get bounded retries: transient failures (engine cold
      // start, fetch hiccups) must not leave an image permanently unscored
      else if (entry.status === 'error' && (entry.errorRetries || 0) < 2 &&
               Date.now() - (entry.errorAt || 0) > 5000) {
        const retries = (entry.errorRetries || 0) + 1;
        resetAndRetrack(img);
        const fresh = state.tracked.get(img);
        if (fresh) fresh.errorRetries = retries;
      }
    }
  }, 2000);

  // ---------- boot ----------
  chrome.storage.local.get('settings', ({ settings }) => {
    if (settings) Object.assign(state.settings, settings);
    state.booted = true;
    if (!state.settings.enabled) return;
    scanAll();
    mo.observe(document.documentElement, {
      childList: true, subtree: true, attributes: true, attributeFilter: ['src', 'srcset', 'sizes']
    });
  });
})();
