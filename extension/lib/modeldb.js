// Sero — model weight resolution & storage.
// Order: packaged file inside the extension -> OPFS cache -> one-time download
// (verified by SHA-256) stored into OPFS. After that the extension never
// touches the network again.
'use strict';

const SeroModelDB = (() => {
  async function opfsDir() {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle('models', { create: true });
  }

  async function sha256Hex(buf) {
    const d = await crypto.subtle.digest('SHA-256', buf);
    return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, '0')).join('');
  }

  async function tryPackaged(path) {
    try {
      const r = await fetch(chrome.runtime.getURL(path));
      if (!r.ok) return null;
      const buf = await r.arrayBuffer();
      return buf.byteLength > 1024 ? buf : null; // ignore placeholder files
    } catch {
      return null;
    }
  }

  async function tryOPFS(name) {
    try {
      const dir = await opfsDir();
      const fh = await dir.getFileHandle(name);
      const f = await fh.getFile();
      if (f.size < 1024) return null;
      return await f.arrayBuffer();
    } catch {
      return null;
    }
  }

  async function saveOPFS(name, buf) {
    const dir = await opfsDir();
    const fh = await dir.getFileHandle(name, { create: true });
    const w = await fh.createWritable();
    await w.write(buf);
    await w.close();
  }

  async function download(spec, onProgress) {
    const r = await fetch(spec.url);
    if (!r.ok) throw new Error(`download failed ${r.status} for ${spec.url}`);
    const total = Number(r.headers.get('content-length')) || 0;
    const reader = r.body.getReader();
    const chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.byteLength;
      if (onProgress) onProgress({ key: spec.key, got, total });
    }
    const buf = new Uint8Array(got);
    let o = 0;
    for (const c of chunks) { buf.set(c, o); o += c.byteLength; }
    if (spec.sha256) {
      const hex = await sha256Hex(buf.buffer);
      if (hex !== spec.sha256.toLowerCase()) {
        throw new Error(`sha256 mismatch for ${spec.key}: got ${hex}`);
      }
    }
    return buf.buffer;
  }

  /**
   * Resolve model bytes for a manifest entry.
   * spec: { key, file, url?, sha256? }
   */
  async function getModelBytes(spec, onProgress) {
    let buf = await tryPackaged(spec.file);
    if (buf) return { buf, from: 'packaged' };
    const opfsName = `${spec.key}.onnx`;
    buf = await tryOPFS(opfsName);
    if (buf) return { buf, from: 'opfs' };
    if (!spec.url) throw new Error(`model ${spec.key} not packaged and no download URL`);
    buf = await download(spec, onProgress);
    await saveOPFS(opfsName, buf);
    return { buf, from: 'downloaded' };
  }

  async function availability(spec) {
    if (await tryPackaged(spec.file)) return 'packaged';
    if (await tryOPFS(`${spec.key}.onnx`)) return 'opfs';
    return 'missing';
  }

  return { getModelBytes, availability };
})();
