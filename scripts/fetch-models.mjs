// Downloads the pinned, publicly hosted model weights into the extension
// directory and verifies their SHA-256, so the packed extension needs no
// runtime network access at all.
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const manifest = JSON.parse(readFileSync(join(root, 'extension', 'models', 'manifest.json'), 'utf8'));

for (const m of manifest.models) {
  if (m.disabled) continue;
  if (!m.url) throw new Error(`${m.key}: no url in manifest — the extension cannot obtain this model`);
  if (!m.sha256) throw new Error(`${m.key}: no sha256 pinned in manifest`);
  console.log(`downloading ${m.key} from ${m.url}`);
  const res = await fetch(m.url);
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${m.url}`);
  const buf = Buffer.from(await res.arrayBuffer());
  const hex = createHash('sha256').update(buf).digest('hex');
  if (hex !== m.sha256.toLowerCase()) {
    throw new Error(`${m.key}: sha256 mismatch (got ${hex})`);
  }
  const dstFile = join(root, 'extension', m.file);
  mkdirSync(dirname(dstFile), { recursive: true });
  writeFileSync(dstFile, buf);
  console.log(`  ok (${(buf.length / 1e6).toFixed(1)} MB, sha256 ${hex.slice(0, 12)}…)`);
}
console.log('all model weights present and verified');
