// Prints SHA-256 + size for each staged model weight, for pinning into
// extension/models/manifest.json when publishing a release.
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { join, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const manifest = JSON.parse(readFileSync(join(root, 'extension', 'models', 'manifest.json'), 'utf8'));

for (const m of manifest.models) {
  const f = join(root, 'extension', m.file);
  if (!existsSync(f)) { console.log(`${m.key}: not staged`); continue; }
  const buf = readFileSync(f);
  const hex = createHash('sha256').update(buf).digest('hex');
  console.log(`${m.key}${m.disabled ? ' (disabled)' : ''}`);
  console.log(`  file:   ${m.file}`);
  console.log(`  size:   ${(buf.length / 1e6).toFixed(1)} MB`);
  console.log(`  sha256: ${hex}`);
}
