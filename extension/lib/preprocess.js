// Sero — image preprocessing for ONNX classifiers.
// Decodes bytes -> resizes per model spec -> normalized Float32 NCHW tensor.
'use strict';

const SeroPreprocess = (() => {
  async function decode(input) {
    // input: Blob
    return await createImageBitmap(input);
  }

  /**
   * Produce a Float32Array (1,3,H,W) for a model spec:
   * { width, height, resizeMode: 'squash'|'shortest_edge_center_crop', mean, std, rescale }
   */
  function toTensor(bitmap, spec) {
    const W = spec.width, H = spec.height;
    const canvas = new OffscreenCanvas(W, H);
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    // white background for images with alpha
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, W, H);

    if (spec.resizeMode === 'shortest_edge_center_crop') {
      // resize shortest edge to spec.shortestEdge (default: crop size), then center-crop WxH
      const se = spec.shortestEdge || Math.max(W, H);
      const scale = se / Math.min(bitmap.width, bitmap.height);
      const sw = W / scale, sh = H / scale; // source rect that maps to WxH after scaling
      const sx = (bitmap.width - sw) / 2, sy = (bitmap.height - sh) / 2;
      ctx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, W, H);
    } else {
      ctx.drawImage(bitmap, 0, 0, W, H);
    }

    const { data } = ctx.getImageData(0, 0, W, H);
    const n = W * H;
    const out = new Float32Array(3 * n);
    const rescale = spec.rescale ?? 1 / 255; // getImageData gives 0..255
    const m = spec.mean, s = spec.std;
    for (let i = 0; i < n; i++) {
      const j = i * 4;
      out[i]         = (data[j]     * rescale - m[0]) / s[0];
      out[n + i]     = (data[j + 1] * rescale - m[1]) / s[1];
      out[2 * n + i] = (data[j + 2] * rescale - m[2]) / s[2];
    }
    return out;
  }

  return { decode, toTensor };
})();
