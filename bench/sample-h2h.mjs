// Sample balanced ai/real image sets from HF parquet shards into folder trees.
// Usage: node sample.mjs <parquet> <outdir> <perClass> <dataset: openfake|tinygen>
import { mkdir, rm, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { asyncBufferFromFile, parquetReadObjects, parquetMetadataAsync } from 'hyparquet';

const [, , srcArg, outArg, perClassArg, kind] = process.argv;
const src = resolve(srcArg);
const out = resolve(outArg);
const perClass = Number(perClassArg || 200);

const file = await asyncBufferFromFile(src);
const meta = await parquetMetadataAsync(file);
const numRows = Number(meta.num_rows);
console.log(`${src}: ${numRows} rows`);

// Deterministic PRNG so runs are reproducible
let seed = 1234567;
const rand = () => (seed = (seed * 48271) % 2147483647) / 2147483647;

function classify(row) {
  if (kind === 'openfake') {
    const label = String(row.label ?? '').toLowerCase();
    const cls = label === 'real' ? 'real' : 'ai';
    return { cls, gen: String(row.model ?? label ?? '') };
  }
  const label = Number(row.label);
  if (label !== 0 && label !== 1) return null;
  return { cls: label === 1 ? 'ai' : 'real', gen: String(row.generator ?? row.class_name ?? '') };
}

function extOf(bytes, path) {
  if (bytes[0] === 0x89 && bytes[1] === 0x50) return 'png';
  if (bytes[8] === 0x57 && bytes[9] === 0x45) return 'webp';
  return 'jpg';
}

await rm(out, { recursive: true, force: true });
await mkdir(`${out}/ai`, { recursive: true });
await mkdir(`${out}/real`, { recursive: true });

const counts = { ai: 0, real: 0 };
const manifest = [];
const WINDOW = 50;
// visit windows in shuffled order so sampling isn't biased by row order
const starts = [];
for (let s = 0; s < numRows; s += WINDOW) starts.push(s);
for (let i = starts.length - 1; i > 0; i--) {
  const j = Math.floor(rand() * (i + 1));
  [starts[i], starts[j]] = [starts[j], starts[i]];
}

for (const start of starts) {
  if (counts.ai >= perClass && counts.real >= perClass) break;
  const rows = await parquetReadObjects({
    file, rowStart: start, rowEnd: Math.min(start + WINDOW, numRows), utf8: false
  });
  for (let k = 0; k < rows.length; k++) {
    const row = rows[k];
    const c = classify(row);
    if (!c || counts[c.cls] >= perClass) continue;
    const bytes = row.image?.bytes;
    if (!bytes || bytes.length < 100) continue;
    const n = counts[c.cls]++;
    const name = `${String(n).padStart(5, '0')}.${extOf(bytes, row.image.path)}`;
    await writeFile(`${out}/${c.cls}/${name}`, bytes);
    manifest.push({ file: `${c.cls}/${name}`, row: start + k, generator: c.gen });
  }
  if ((counts.ai + counts.real) % 100 < WINDOW / 10) process.stdout.write(`\r ai=${counts.ai} real=${counts.real} `);
}
await writeFile(`${out}/manifest.json`, JSON.stringify(manifest, null, 1));
console.log(`\ndone: ai=${counts.ai} real=${counts.real} -> ${out}`);
