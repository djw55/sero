// Run Sero's shipping engine (extension sw -> offscreen ONNX ensemble) over a
// labeled ai/ real/ folder tree, and report balanced accuracy at the 0.65
// displayed threshold. Usage: node sero-folder-bench.mjs <folder> [--out file.json]
// Per-image scores (incl. perModelRaw for fit-stack.py/loco.py) are written to
// <folder>/sero-results.json, or to --out when given.
import { createServer } from 'node:http';
import { readFileSync, readdirSync, existsSync } from 'node:fs';
import { join, resolve, extname } from 'node:path';
import { homedir } from 'node:os';
import { writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { dirname } from 'node:path';
import puppeteer from 'puppeteer-core';

const SERO = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const argv = process.argv.slice(2);
const outIdx = argv.indexOf('--out');
const outFile = outIdx >= 0 ? resolve(argv.splice(outIdx, 2)[1]) : null;
const root = resolve(argv[0]);
const MIME = { '.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp' };

const samples = [];
for (const label of ['ai', 'real']) {
  for (const f of readdirSync(join(root, label))) {
    if (MIME[extname(f).toLowerCase()]) samples.push({ label, rel: `${label}/${f}` });
  }
}
console.log(`${samples.length} samples from ${root}`);

const server = createServer((req, res) => {
  const p = join(root, decodeURIComponent(new URL(req.url, 'http://x').pathname));
  if (!existsSync(p)) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'content-type': MIME[extname(p).toLowerCase()] || 'application/octet-stream' });
  res.end(readFileSync(p));
});
await new Promise((r) => server.listen(8461, '127.0.0.1', r));

function findCFT() {
  for (const cache of [join(SERO, 'chrome'), join(homedir(), '.cache', 'puppeteer', 'chrome')]) {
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
  protocolTimeout: 600000,
  args: [
    `--disable-extensions-except=${join(SERO, 'extension')}`,
    `--load-extension=${join(SERO, 'extension')}`,
    '--no-first-run'
  ]
});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

try {
  const offTarget = await browser.waitForTarget((t) => t.url().endsWith('offscreen.html'), { timeout: 30000 });
  const s = await offTarget.createCDPSession();
  for (let i = 0; i < 30; i++) {
    const r = await s.send('Runtime.evaluate', {
      expression: 'typeof __sero === "object" && __sero.Engine.models.length >= 2', returnByValue: true
    });
    if (r.result.value === true) break;
    await sleep(1000);
  }
  console.log('engine ready');

  async function analyze(rel) {
    const url = `http://127.0.0.1:8461/${rel}`;
    const r = await s.send('Runtime.evaluate', {
      expression: `new Promise((res) => chrome.runtime.sendMessage({ t: 'analyze', url: ${JSON.stringify(url)} }, (x) => res(JSON.stringify(x))))`,
      awaitPromise: true, returnByValue: true
    });
    return JSON.parse(r.result.value ?? 'null');
  }

  const results = [];
  const t0 = Date.now();
  const CONC = 4;
  let idx = 0;
  await Promise.all(Array.from({ length: CONC }, async () => {
    while (idx < samples.length) {
      const sample = samples[idx++];
      const resp = await analyze(sample.rel);
      results.push({ ...sample, prob: resp && resp.ok ? resp.prob : null, ms: resp?.ms, perModel: resp?.perModel, perModelRaw: resp?.perModelRaw, error: resp?.error });
      if (results.length % 50 === 0) {
        console.log(`  ${results.length}/${samples.length} (${((Date.now() - t0) / results.length).toFixed(0)} ms/img)`);
      }
    }
  }));

  const TH = 0.65;
  const ok = results.filter((r) => r.prob !== null);
  const ai = ok.filter((r) => r.label === 'ai');
  const real = ok.filter((r) => r.label === 'real');
  const aiRecall = ai.filter((r) => r.prob >= TH).length / ai.length;
  const realRecall = real.filter((r) => r.prob < TH).length / real.length;
  console.log(`\nSero @ ${TH}: n=${ok.length} (errors=${results.length - ok.length})`);
  console.log(`AI recall:   ${(aiRecall * 100).toFixed(1)}% (${ai.length})`);
  console.log(`Real recall: ${(realRecall * 100).toFixed(1)}% (${real.length})`);
  console.log(`Balanced accuracy: ${((aiRecall + realRecall) / 2 * 100).toFixed(1)}%`);
  await writeFile(outFile || join(root, 'sero-results.json'), JSON.stringify(results, null, 1));
} finally {
  await browser.close();
  server.close();
}
