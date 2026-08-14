// E2E smoke test: loads the unpacked extension in Chrome, serves a local test
// page, and verifies every image receives a Sero verdict attribute.
import { createServer } from 'node:http';
import { readFileSync, existsSync, readdirSync } from 'node:fs';
import { join, resolve, dirname, extname } from 'node:path';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const testDir = join(root, 'test');
// branded Chrome >=137 silently ignores --load-extension; prefer Chrome for Testing
// (npx @puppeteer/browsers install chrome@stable) from the puppeteer cache.
function findCFT() {
  const cache = join(homedir(), '.cache', 'puppeteer', 'chrome');
  if (!existsSync(cache)) return null;
  for (const build of readdirSync(cache).sort().reverse()) {
    const exe = join(cache, build, 'chrome-win64', 'chrome.exe');
    if (existsSync(exe)) return exe;
  }
  return null;
}
const CHROME = process.env.CHROME_PATH || findCFT() || 'C:/Program Files/Google/Chrome/Application/chrome.exe';

const MIME = { '.html': 'text/html', '.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp' };

const server = createServer((req, res) => {
  const path = new URL(req.url, 'http://x').pathname;
  const file = join(testDir, path === '/' ? 'page.html' : path.slice(1));
  if (!existsSync(file)) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'content-type': MIME[extname(file)] || 'application/octet-stream' });
  res.end(readFileSync(file));
});
await new Promise((r) => server.listen(8123, '127.0.0.1', r));

const extPath = join(root, 'extension');
const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: 'new',
  args: [
    `--disable-extensions-except=${extPath}`,
    `--load-extension=${extPath}`,
    '--no-first-run',
    '--window-size=1200,900'
  ]
});

try {
  const page = await browser.newPage();
  page.on('console', (m) => {
    const t = m.text();
    if (t.includes('sero')) console.log('[page]', t);
  });
  const t0 = Date.now();
  await page.goto('http://127.0.0.1:8123/', { waitUntil: 'load' });

  await page.waitForFunction(
    () => [...document.images].every((i) => i.dataset.seroAiProb || i.dataset.seroError),
    { timeout: 180000, polling: 500 }
  );
  const results = await page.evaluate(() =>
    [...document.images].map((i) => ({
      id: i.id, prob: i.dataset.seroAiProb, verdict: i.dataset.seroVerdict
    }))
  );
  console.log(`all images analyzed in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
  console.table(results);

  // timing of a second page load (warm engine)
  const t1 = Date.now();
  await page.reload({ waitUntil: 'load' });
  await page.waitForFunction(
    () => [...document.images].every((i) => i.dataset.seroAiProb),
    { timeout: 60000, polling: 200 }
  );
  console.log(`warm re-analysis in ${((Date.now() - t1) / 1000).toFixed(1)}s`);

  // dynamically replaced images must lose their stale verdict and re-analyze;
  // img2 is the AI test image, so both swapped elements must flip to 'ai'
  const t2 = Date.now();
  await page.evaluate(() => {
    document.getElementById('img1').src = 'img2.png';            // cached result path
    document.getElementById('img3').src = 'img2.png?v=swap';     // fresh fetch path
  });
  try {
    await page.waitForFunction(
      () => ['img1', 'img3'].every((id) => document.getElementById(id).dataset.seroVerdict === 'ai'),
      { timeout: 60000, polling: 500 }
    );
  } catch (e) {
    console.error('swap state at timeout:', await page.evaluate(() =>
      ['img1', 'img3'].map((id) => {
        const i = document.getElementById(id);
        return { id, src: i.currentSrc, verdict: i.dataset.seroVerdict, prob: i.dataset.seroAiProb, err: i.dataset.seroError };
      })
    ));
    throw e;
  }
  console.log(`src-swap re-analysis in ${((Date.now() - t2) / 1000).toFixed(1)}s`);
  console.log('E2E OK');
} finally {
  await browser.close();
  server.close();
}
