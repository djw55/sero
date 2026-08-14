// Diagnostic run: keep browser open, dump targets/console/errors.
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
  dumpio: true,
  args: [
    `--disable-extensions-except=${extPath}`,
    `--load-extension=${extPath}`,
    '--no-first-run',
    '--window-size=1200,900'
  ]
});
browser.on('disconnected', () => console.log('!! browser disconnected'));

const page = await browser.newPage();
page.on('console', (m) => console.log('[page console]', m.type(), m.text()));
page.on('pageerror', (e) => console.log('[page error]', e.message));
page.on('error', (e) => console.log('[page crash]', e.message));

await page.goto('http://127.0.0.1:8123/', { waitUntil: 'load' });
console.log('navigated ok');

for (let i = 0; i < 24; i++) {
  await new Promise((r) => setTimeout(r, 5000));
  try {
    const targets = browser.targets().map((t) => `${t.type()}:${t.url()}`);
    const state = await page.evaluate(() =>
      [...document.images].map((im) => ({
        id: im.id,
        prob: im.dataset.seroAiProb || null,
        badges: document.querySelectorAll('.sero-badge').length
      }))
    );
    console.log(`t=${(i + 1) * 5}s`, JSON.stringify(state), '| targets:', targets.join(' , '));
    if (state.every((s) => s.prob)) break;
  } catch (e) {
    console.log('poll failed:', e.message);
    break;
  }
}
await browser.close();
server.close();
