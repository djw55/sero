// Sero — popup UI
'use strict';

const $ = (id) => document.getElementById(id);

const DEFAULTS = {
  enabled: true,
  mode: 'badge+blur',
  threshold: 0.65,
  showRealBadges: true,
  minSize: 64
};

let settings = { ...DEFAULTS };

// keep the slider's filled track in sync with its value (styled via --fill)
function paintRange() {
  const r = $('threshold');
  const pct = ((r.value - r.min) / (r.max - r.min)) * 100;
  r.style.setProperty('--fill', `${pct}%`);
}

async function load() {
  const { settings: s } = await chrome.storage.local.get('settings');
  settings = { ...DEFAULTS, ...(s || {}) };
  $('enabled').checked = settings.enabled;
  $('mode').value = settings.mode;
  $('threshold').value = Math.round(settings.threshold * 100);
  $('thVal').textContent = `${Math.round(settings.threshold * 100)}%`;
  $('showReal').checked = settings.showRealBadges;
  paintRange();
}

function save() {
  chrome.storage.local.set({ settings });
}

$('enabled').addEventListener('change', (e) => { settings.enabled = e.target.checked; save(); });
$('mode').addEventListener('change', (e) => { settings.mode = e.target.value; save(); });
$('threshold').addEventListener('input', (e) => {
  $('thVal').textContent = `${e.target.value}%`;
  settings.threshold = Number(e.target.value) / 100;
  paintRange();
});
$('threshold').addEventListener('change', save);
$('showReal').addEventListener('change', (e) => { settings.showRealBadges = e.target.checked; save(); });

async function refreshStats() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab?.id) return;
  // content runs in all frames; pin to the top document so an iframe's
  // (usually empty) stats can't win the response race
  chrome.tabs.sendMessage(tab.id, { t: 'getPageStats' }, { frameId: 0 }, (resp) => {
    if (chrome.runtime.lastError || !resp) return;
    $('analyzed').textContent = String(resp.analyzed);
    $('flagged').textContent = String(resp.flagged);
  });
}

function refreshEngine() {
  chrome.runtime.sendMessage({ t: 'engineStatus' }, (resp) => {
    if (chrome.runtime.lastError || !resp || !resp.ok) {
      $('engine').textContent = 'Engine: not ready — open setup from the options page.';
      return;
    }
    const parts = [`backend ${resp.backend}${resp.webgpu ? '' : ' (no WebGPU)'}`];
    if (resp.stats?.images) parts.push(`avg ${Math.round(resp.stats.emaMs)} ms/image`);
    const missing = (resp.models || []).filter((m) => m.availability === 'missing');
    if (missing.length) {
      $('engine').innerHTML = `Engine: weights missing — <a href="#" id="setupLink">run setup</a>`;
      $('setupLink').addEventListener('click', () => chrome.runtime.openOptionsPage());
      return;
    }
    $('engine').textContent = `Engine: ${parts.join(' · ')}`;
  });
}

load();
refreshStats();
refreshEngine();
setInterval(refreshStats, 1500);
