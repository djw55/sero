// Does thumbnail size drive false positives? Run the same Commons photos
// through the live engine at 330px vs 1280px.
import { join, resolve, dirname } from 'node:path';
import { existsSync, readdirSync } from 'node:fs';
import { homedir } from 'node:os';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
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

const FILES = [
  'Gjipe_beach,_Albania.JPG',
  'Lake_Shkopeti,_Albania.jpg',
  'Tadrart01.JPG',
  'Fryxellsee_Opt.jpg',
  'Llao_Llao_Peninsula.jpg',
  'Tanguar_haor,_Bangladesh_01.jpg',
  'Fitz_Roy_1.jpg'
];

const browser = await puppeteer.launch({
  executablePath: chromePath(),
  headless: 'new',
  args: [
    `--disable-extensions-except=${join(root, 'extension')}`,
    `--load-extension=${join(root, 'extension')}`,
    '--no-first-run'
  ]
});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

try {
  const offTarget = await browser.waitForTarget((t) => t.url().endsWith('offscreen.html'), { timeout: 30000 });
  const s = await offTarget.createCDPSession();
  for (let i = 0; i < 30; i++) {
    const r = await s.send('Runtime.evaluate', {
      expression: 'typeof __sero === "object" && __sero.Engine.models.length', returnByValue: true
    });
    if (r.result.value === 2) break;
    await sleep(1000);
  }

  async function analyze(url) {
    const r = await s.send('Runtime.evaluate', {
      expression: `new Promise((res) => chrome.runtime.sendMessage({ t: 'analyze', url: ${JSON.stringify(url)} }, (x) => res(JSON.stringify(x))))`,
      awaitPromise: true, returnByValue: true
    });
    return JSON.parse(r.result.value ?? 'null');
  }

  for (const f of FILES) {
    const base = `https://commons.wikimedia.org/wiki/Special:FilePath/${encodeURIComponent(f)}`;
    const small = await analyze(`${base}?width=495`);
    const big = await analyze(`${base}?width=660`);
    const fmt = (x) => (x && x.ok ? (x.prob * 100).toFixed(0) + '%' : `ERR ${x && x.error}`);
    console.log(`${f}: 495px -> AI ${fmt(small)} | 660px -> AI ${fmt(big)}`);
  }
} finally {
  await browser.close();
}
