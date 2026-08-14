// Deep diagnostic: attach console listeners to every extension target.
import { createServer } from 'node:http';
import { readFileSync, existsSync } from 'node:fs';
import { join, resolve, dirname, extname } from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const testDir = join(root, 'test');
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const MIME = { '.html': 'text/html', '.png': 'image/png', '.jpg': 'image/jpeg' };

const server = createServer((req, res) => {
  const file = join(testDir, req.url === '/' ? 'page.html' : req.url.slice(1));
  if (!existsSync(file)) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'content-type': MIME[extname(file)] || 'application/octet-stream' });
  res.end(readFileSync(file));
});
await new Promise((r) => server.listen(8123, '127.0.0.1', r));

const extPath = join(root, 'extension');
const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: 'new',
  dumpio: false,
  args: [
    `--disable-extensions-except=${extPath}`,
    `--load-extension=${extPath}`,
    '--no-first-run'
  ]
});
browser.on('disconnected', () => console.log('!! browser disconnected'));

async function attach(target) {
  const type = target.type();
  const url = target.url();
  if (!url.startsWith('chrome-extension://')) return;
  try {
    if (type === 'service_worker' || type === 'background_page' || type === 'other') {
      const w = await target.worker?.() || null;
      // use CDP directly for console
      const s = await target.createCDPSession();
      await s.send('Runtime.enable');
      s.on('Runtime.consoleAPICalled', (e) => {
        const args = e.args.map((a) => a.value ?? a.description ?? '').join(' ');
        console.log(`[${type}]`, args);
      });
      s.on('Runtime.exceptionThrown', (e) => {
        console.log(`[${type} EXCEPTION]`, e.exceptionDetails.text,
          e.exceptionDetails.exception?.description || '');
      });
    } else if (type === 'page') {
      const p = await target.page();
      p?.on('console', (m) => console.log(`[ext page ${url.split('/').pop()}]`, m.text()));
      p?.on('pageerror', (e) => console.log(`[ext page ERROR]`, e.message));
    }
  } catch (e) {
    console.log('attach failed', type, url, e.message);
  }
}

browser.on('targetcreated', attach);
for (const t of browser.targets()) await attach(t);

const page = await browser.newPage();
page.on('console', (m) => console.log('[page]', m.text()));
page.on('pageerror', (e) => console.log('[page ERROR]', e.message));
await page.goto('http://127.0.0.1:8123/', { waitUntil: 'load' });
console.log('navigated');

for (let i = 0; i < 30; i++) {
  await new Promise((r) => setTimeout(r, 4000));
  try {
    const state = await page.evaluate(() =>
      [...document.images].map((im) => im.dataset.seroAiProb || null));
    console.log(`t=${(i + 1) * 4}s`, JSON.stringify(state));
    if (state.every(Boolean)) { console.log('ALL ANALYZED'); break; }
  } catch (e) {
    console.log('poll failed:', e.message);
    break;
  }
}
try { await browser.close(); } catch {}
server.close();
