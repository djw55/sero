// Dev helper: copy locally exported ONNX models (models_out/) into the
// extension so it can be loaded unpacked without any runtime download.
// Reads extension/models/manifest.json to know which models are active.
import { cpSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const manifest = JSON.parse(readFileSync(join(root, 'extension', 'models', 'manifest.json'), 'utf8'));

for (const m of manifest.models) {
  if (m.disabled) continue;
  const srcFile = join(root, 'models_out', m.key, m.variant === 'fp32' ? 'model.onnx' : 'model.int8.onnx');
  const dstFile = join(root, 'extension', m.file);
  if (!existsSync(srcFile)) {
    console.error(`missing ${srcFile} — run tools/export_onnx.py first`);
    process.exitCode = 1;
    continue;
  }
  mkdirSync(dirname(dstFile), { recursive: true });
  cpSync(srcFile, dstFile);
  console.log(`staged ${m.key} -> ${m.file}`);
}
