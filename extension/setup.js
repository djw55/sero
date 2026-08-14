// Sero — one-time setup page.
// Verifies model weights are present (packaged with the extension or already
// cached in OPFS); if not, performs the single permitted download and stores
// them locally. Also warms up the inference engine.
'use strict';

const $ = (id) => document.getElementById(id);

const totals = new Map(); // key -> {got, total}

chrome.runtime.onMessage.addListener((msg) => {
  if (msg && msg.t === 'downloadProgress') {
    totals.set(msg.key, { got: msg.got, total: msg.total });
    let got = 0, total = 0;
    for (const v of totals.values()) { got += v.got; total += v.total; }
    if (total > 0) {
      $('bar').style.display = '';
      $('bar').value = Math.round((got / total) * 100);
      $('detail').textContent = `Downloading weights… ${(got / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB`;
    }
  }
});

function ensureModels() {
  return new Promise((resolve) => {
    chrome.runtime.sendMessage({ t: 'ensureModels' }, (resp) => {
      if (chrome.runtime.lastError) resolve({ ok: false, error: chrome.runtime.lastError.message });
      else resolve(resp || { ok: false, error: 'no response' });
    });
  });
}

async function run() {
  $('status').textContent = 'Preparing the on-device engine…';
  $('go').style.display = 'none';
  const r = await ensureModels();
  if (r.ok) {
    $('status').textContent = '✓ Ready — Sero is fully local from here on.';
    $('status').className = 'ok';
    $('bar').style.display = 'none';
    $('detail').textContent = `Engine loaded in ${r.loadMs} ms using the ${r.backend} backend. You can close this tab.`;
  } else {
    $('status').textContent = 'Setup failed';
    $('status').className = 'err';
    $('detail').textContent = `${r.error || 'unknown error'} — check your connection and retry.`;
    $('go').style.display = '';
    $('go').textContent = 'Retry';
  }
}

$('go').addEventListener('click', run);
run();
