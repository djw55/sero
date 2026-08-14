// Probe the offscreen document's internals directly.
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
  args: [`--disable-extensions-except=${extPath}`, `--load-extension=${extPath}`, '--no-first-run']
});

// wait for offscreen target
const offTarget = await browser.waitForTarget(
  (t) => t.url().endsWith('offscreen.html'), { timeout: 30000 }
);
console.log('offscreen target type:', offTarget.type());
const s = await offTarget.createCDPSession();
await s.send('Runtime.enable');
s.on('Runtime.consoleAPICalled', (e) => {
  console.log('[offscreen]', e.args.map((a) => a.value ?? a.description ?? '').join(' '));
});

async function evalOff(expr, awaitPromise = false) {
  const r = await s.send('Runtime.evaluate', { expression: expr, awaitPromise, returnByValue: true });
  if (r.exceptionDetails) return `EXC: ${r.exceptionDetails.text} ${r.exceptionDetails.exception?.description || ''}`;
  return r.result.value ?? r.result.description;
}

console.log('crossOriginIsolated:', await evalOff('self.crossOriginIsolated'));
console.log('threads:', await evalOff('__sero ? __sero.ort.env.wasm.numThreads : "n/a"'));
console.log('href:', await evalOff('location.href'));
console.log('readyState:', await evalOff('document.readyState'));
console.log('scripts:', await evalOff('[...document.scripts].map(x => x.src).join(" | ")'));
console.log('html head:', await evalOff('document.documentElement.outerHTML.slice(0, 400)'));
console.log('typeof ort:', await evalOff('typeof ort'));
console.log('typeof SeroModelDB:', await evalOff('typeof SeroModelDB'));

for (let i = 0; i < 12; i++) {
  const ready = await evalOff('typeof globalThis.__sero');
  console.log(`t=${i * 5}s module loaded:`, ready, '| listeners:', await evalOff('chrome.runtime.onMessage.hasListeners()'));
  if (ready === 'object') break;
  await new Promise((r) => setTimeout(r, 5000));
}

console.log('ensureInit ->', await evalOff('__sero.ensureInit().then(() => "init ok", (e) => "init FAILED: " + (e.stack || e))', true));
console.log('models:', await evalOff('__sero.Engine.models.length'), 'backend:', await evalOff('__sero.Engine.backend'));

for (const img of ['img1.png', 'img2.png', 'img3.png']) {
  const out = await evalOff(
    `__sero.handleAnalyze({url: 'http://127.0.0.1:8123/${img}'}).then(r => JSON.stringify(r), e => 'ANALYZE FAILED: ' + (e.stack || e))`,
    true
  );
  console.log(img, '->', out);
  const tsum = await evalOff(`(async () => {
    const blob = await (await fetch('http://127.0.0.1:8123/${img}')).blob();
    const bm = await createImageBitmap(blob);
    const spec = __sero.Engine.models[0].spec;
    const t = SeroPreprocess.toTensor(bm, spec);
    let s = 0, mn = 1e9, mx = -1e9;
    for (let i = 0; i < t.length; i += 97) { s += t[i]; mn = Math.min(mn, t[i]); mx = Math.max(mx, t[i]); }
    return 'bm=' + bm.width + 'x' + bm.height + ' sum=' + s.toFixed(2) + ' min=' + mn.toFixed(3) + ' max=' + mx.toFixed(3);
  })()`, true);
  console.log(img, 'tensor:', tsum);
}

// wasm EP comparison
console.log('wasm test:', await evalOff(`(async () => {
  const ort = __sero.ort;
  const buf = await (await fetch(chrome.runtime.getURL('models/ateeqq-siglip2/model.int8.onnx'))).arrayBuffer();
  const sess = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'] });
  const spec = __sero.Engine.models[0].spec;
  const outs = [];
  for (const img of ['img1.png', 'img2.png', 'img3.png']) {
    const blob = await (await fetch('http://127.0.0.1:8123/' + img)).blob();
    const bm = await createImageBitmap(blob);
    const t = SeroPreprocess.toTensor(bm, spec);
    const r = await sess.run({ pixel_values: new ort.Tensor('float32', t, [1, 3, spec.height, spec.width]) });
    const l = r[Object.keys(r)[0]].data;
    outs.push(img + ': ' + Array.from(l).map(x => x.toFixed(3)).join(','));
  }
  return outs.join(' | ');
})()`, true));

await browser.close();
server.close();
