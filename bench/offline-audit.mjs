// Compliance audit: load the packaged extension, analyze images (including
// C2PA-signed ones), and record EVERY network request any extension context
// makes. The only permitted destinations are the image URLs themselves and
// chrome-extension:// local resources. Anything else — a cloud manifest, an
// OCSP responder, telemetry — fails the audit.
import { createServer } from 'node:http';
import { readFileSync, readdirSync, existsSync } from 'node:fs';
import { join, resolve, extname, dirname } from 'node:path';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const SERO = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const dir = resolve(process.argv[2]);
const MIME = { '.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp' };
const PORT = 8479;

const server = createServer((req, res) => {
  const p = join(dir, decodeURIComponent(new URL(req.url, 'http://x').pathname));
  if (!existsSync(p)) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'content-type': MIME[extname(p).toLowerCase()] || 'application/octet-stream' });
  res.end(readFileSync(p));
});
await new Promise((r) => server.listen(PORT, '127.0.0.1', r));

function findCFT() {
  for (const cache of [join(SERO, 'chrome'), join(homedir(), '.cache', 'puppeteer', 'chrome')]) {
    if (!existsSync(cache)) continue;
    for (const b of readdirSync(cache).sort().reverse()) {
      const exe = join(cache, b, 'chrome-win64', 'chrome.exe');
      if (existsSync(exe)) return exe;
    }
  }
}

function chromePath() {
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
  const found = findCFT();
  if (found) return found;
  throw new Error(
    'Chrome for Testing not found. Install it (npx @puppeteer/browsers install chrome@stable) ' +
    'or set CHROME_PATH to a Chrome binary. Branded Chrome >=137 ignores --load-extension, ' +
    'so Chrome for Testing is required.'
  );
}

const browser = await puppeteer.launch({
  executablePath: chromePath(), headless: 'new', protocolTimeout: 300000,
  args: [`--disable-extensions-except=${join(SERO, 'extension')}`,
         `--load-extension=${join(SERO, 'extension')}`, '--no-first-run']
});

const requests = [];
async function watch(target) {
  // attach to every context that can issue requests — pages, the service
  // worker, the offscreen document ('other'), and worker threads (the c2pa
  // worker and ort-web's wasm thread pool)
  if (!['page', 'service_worker', 'background_page', 'other',
        'webworker', 'shared_worker'].includes(target.type())) return;
  try {
    const s = await target.createCDPSession();
    await s.send('Network.enable');
    s.on('Network.requestWillBeSent', (e) => requests.push(e.request.url));
  } catch { /* target not attachable */ }
}

try {
  for (const t of browser.targets()) await watch(t);
  browser.on('targetcreated', watch);

  const off = await browser.waitForTarget((t) => t.url().endsWith('offscreen.html'), { timeout: 30000 });
  const s = await off.createCDPSession();
  for (let i = 0; i < 60; i++) {
    const r = await s.send('Runtime.evaluate', {
      expression: 'typeof __sero === "object" && __sero.Engine.models.length >= 2', returnByValue: true
    });
    if (r.result.value === true) break;
    await new Promise((x) => setTimeout(x, 1000));
  }

  const files = readdirSync(dir).filter((f) => MIME[extname(f).toLowerCase()]);
  for (const f of files) {
    const url = `http://127.0.0.1:${PORT}/${f}`;
    const r = await s.send('Runtime.evaluate', {
      expression: `new Promise((res) => chrome.runtime.sendMessage({ t: 'analyze', url: ${JSON.stringify(url)} }, (x) => res(JSON.stringify(x))))`,
      awaitPromise: true, returnByValue: true
    });
    const out = JSON.parse(r.result.value ?? 'null');
    console.log(`${f}: prob=${out?.prob?.toFixed(3)} via=${out?.via}`);
  }
  await new Promise((x) => setTimeout(x, 2000));

  const allowed = (u) =>
    u.startsWith(`http://127.0.0.1:${PORT}/`) ||
    u.startsWith('chrome-extension://') ||
    u.startsWith('blob:') || u.startsWith('data:');
  const external = [...new Set(requests.filter((u) => !allowed(u)))];
  console.log(`\n${requests.length} requests observed, ${external.length} external`);
  if (external.length) {
    console.log('FAIL — external requests:');
    for (const u of external) console.log('  ' + u);
    process.exitCode = 1;
  } else {
    console.log('PASS — no network access beyond the images themselves');
  }
} finally {
  await browser.close();
  server.close();
}
