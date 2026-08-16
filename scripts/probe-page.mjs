// Diagnostic: open one page with the extension and report badge/track state.
import { join, resolve, dirname } from 'node:path';
import { existsSync, readdirSync } from 'node:fs';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const URL = process.argv[2] || 'https://commons.wikimedia.org/wiki/Commons:Featured_pictures/Places/Natural';

function findCFT() {
  for (const cache of [join(root, 'chrome'), join(homedir(), '.cache', 'puppeteer', 'chrome')]) {
    if (!existsSync(cache)) continue;
    for (const build of readdirSync(cache).sort().reverse()) {
      const exe = join(cache, build, 'chrome-win64', 'chrome.exe');
      if (existsSync(exe)) return exe;
    }
  }
  return null;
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
  executablePath: chromePath(),
  headless: 'new',
  defaultViewport: { width: 1280, height: 800 },
  args: [
    `--disable-extensions-except=${join(root, 'extension')}`,
    `--load-extension=${join(root, 'extension')}`,
    '--no-first-run'
  ]
});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

try {
  const page = await browser.newPage();
  page.on('console', (m) => { if (m.text().includes('sero')) console.log('[page]', m.text()); });
  await page.goto(URL, { waitUntil: 'networkidle2', timeout: 60000 }).catch(() => {});
  for (let i = 0; i < 8; i++) {
    await sleep(5000);
    const s = await page.evaluate(() => {
      const imgs = [...document.images];
      const done = imgs.filter((i) => i.dataset.seroAiProb);
      return {
        imgs: imgs.length,
        withProb: done.length,
        flaggedAI: done.filter((i) => i.dataset.seroVerdict === 'ai').length,
        detail: done.slice(0, 30).map((i) =>
          `${i.naturalWidth}x${i.naturalHeight} p=${(+i.dataset.seroAiProb).toFixed(2)} ${i.currentSrc.split('/').pop().slice(0, 40)}`)
      };
    });
    console.log(`t=${(i + 1) * 5}s`, JSON.stringify(s, null, 0));
    if (s.withProb + s.withErr >= s.imgs && s.imgs > 0) break;
  }
} finally {
  await browser.close();
}
