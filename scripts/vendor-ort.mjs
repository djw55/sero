// Copies the pinned onnxruntime-web runtime into extension/vendor/ort/.
import { cpSync, mkdirSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const src = join(root, 'node_modules', 'onnxruntime-web', 'dist');
const dst = join(root, 'extension', 'vendor', 'ort');
mkdirSync(dst, { recursive: true });

const wanted = (f) =>
  f === 'ort.all.bundle.min.mjs' ||
  f === 'ort.all.min.js' ||
  f === 'ort.all.min.js.map' ||
  f.endsWith('.wasm') ||
  (f.startsWith('ort-wasm') && f.endsWith('.mjs'));

let n = 0;
for (const f of readdirSync(src)) {
  if (wanted(f)) {
    cpSync(join(src, f), join(dst, f));
    n++;
    console.log('vendored', f);
  }
}
if (n === 0) throw new Error('no ort files found — did npm ci run?');
console.log(`done (${n} files)`);
