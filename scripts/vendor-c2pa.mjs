// Copies the pinned c2pa-js runtime into extension/vendor/c2pa/.
// Content Authenticity Initiative reference implementation (MIT) — used to
// cryptographically verify C2PA manifests on-device instead of trusting a
// byte-level string match.
import { cpSync, mkdirSync, existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const dst = join(root, 'extension', 'vendor', 'c2pa');
mkdirSync(dst, { recursive: true });

const files = [
  [join(root, 'node_modules', 'c2pa', 'dist', 'c2pa.esm.min.js'), 'c2pa.esm.min.js'],
  [join(root, 'node_modules', 'c2pa', 'dist', 'c2pa.worker.min.js'), 'c2pa.worker.min.js'],
  [join(root, 'node_modules', 'c2pa', 'dist', 'assets', 'wasm', 'toolkit_bg.wasm'), 'toolkit_bg.wasm']
];

for (const [src, name] of files) {
  if (!existsSync(src)) throw new Error(`missing ${src} — did npm ci run?`);
  cpSync(src, join(dst, name));
  console.log('vendored', name);
}
console.log(`done (${files.length} files)`);
