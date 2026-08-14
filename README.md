# Sero — Local AI Image Detector for Chrome

Sero is a Manifest V3 Chrome extension that detects AI-generated images **entirely on your device**. It runs real ONNX neural-network inference inside the browser (WebAssembly SIMD, multithreaded via cross-origin isolation) plus a byte-level provenance scan (C2PA / XMP / generator metadata). No cloud APIs, no local servers, no telemetry — image data never leaves the browser.

- Every analyzed image gets a visible badge with a confidence score (`AI 87%` / `Real 92%`) and machine-readable attributes (`data-sero-ai-prob`, `data-sero-verdict`) on the `<img>` element.
- Images at or above the AI-confidence threshold (default **65%**) are flagged and optionally blurred (click the badge to reveal).
- All images on a page are analyzed automatically — including below-the-fold and background-tab images — viewport-first.
- After the one-time model install, Sero works fully offline.

## How it works

| Stage | Where | What happens |
|---|---|---|
| Discovery | content script | Finds every `<img>` ≥ 64px, watches DOM mutations & lazy loads |
| Fetch | service worker | Downloads the image bytes using extension host permissions (no cookies) |
| Provenance scan | offscreen document | Byte-level scan for C2PA manifests, XMP `trainedAlgorithmicMedia`, Stable-Diffusion/ComfyUI/NovelAI PNG chunks, camera EXIF |
| Inference | offscreen document | ONNX image classifier(s) via onnxruntime-web (WASM SIMD, threaded); calibrated ensemble of logits |
| Verdict | content script | Badge + optional blur; confidence = calibrated P(AI-generated) |

The classifier ensemble and its calibration were selected on a 4,800-image local benchmark (OpenFake test splits incl. in-the-wild Reddit images, Midjourney MJHQ-30K, DiffusionDB, COCO, Food101) with web-realistic degradations (downsizing, JPEG/WebP recompression). Calibration maps the accuracy-optimal operating point exactly to the 65% displayed-confidence threshold.

## Build from source

Prerequisites: Node.js ≥ 20. (Python is only needed if you want to re-export the ONNX models yourself; it is **not** required to build or run the extension.)

```bash
npm ci
npm run build          # vendors the pinned onnxruntime-web runtime into extension/vendor/ort
npm run fetch-models   # downloads the pinned model weights (SHA-256 verified) into extension/models
```

`fetch-models` performs the one-time download of the publicly hosted model weights (converted ONNX, URLs + hashes pinned in `extension/models/manifest.json`). After this the packaged extension needs **zero** network access.

> Alternative: skip `fetch-models` and just load the extension — on first run the setup page performs the same verified download once and caches the weights in browser storage (OPFS).

### Reproducing the model conversion (optional)

The ONNX files are deterministic exports of publicly available Hugging Face checkpoints:

```bash
python -m venv .venv && .venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/pip install "transformers>=4.45" "optimum[onnxruntime]" onnx onnxscript onnxruntime pillow numpy
.venv/Scripts/python tools/export_onnx.py      # optimum-supported architectures
.venv/Scripts/python tools/export_manual.py    # SigLIP2 (manual torch.onnx export)
.venv/Scripts/python tools/export_xrayon.py    # ConvNeXtV2 (288-px shortest-edge preprocessing)
npm run stage-models                            # copy exported weights into the extension
```

## Install

1. Open `chrome://extensions`
2. Enable **Developer mode** (top right)
3. **Load unpacked** → select the `extension/` folder
4. The setup tab verifies (or downloads) the model weights and warms up the engine — wait for the green "Ready".
5. Browse. Badges appear on analyzed images; the toolbar popup shows per-page stats, threshold, and blur settings.

Optional: enable "Allow access to file URLs" in the extension details if you want `file://` pages analyzed.

## Evaluation notes

- Confidence displayed is calibrated **P(AI-generated)**; an image counts as "AI" when `confidence ≥ 0.65` (the popup slider changes only the UI flagging, not the reported score).
- Machine-readable results per image: `img.dataset.seroAiProb` (0–1 string), `img.dataset.seroVerdict` (`ai`/`real`).
- Everything after the initial weight download is offline; the extension performs no other network requests.

## Repository layout

```
extension/          the unpacked MV3 extension (load this in Chrome)
  manifest.json     MV3 manifest (COOP/COEP for threaded WASM)
  content.js        image discovery, badges, blur
  sw.js             service worker: fetch, cache, routing
  offscreen.js      ONNX inference engine (onnxruntime-web)
  lib/              metadata scanner, preprocessing, model storage (OPFS)
  models/           model manifest (+ weights after fetch-models)
  vendor/ort/       pinned onnxruntime-web runtime (npm run build)
scripts/            build, model download, E2E test (Puppeteer)
tools/              Python ONNX export scripts (reproducibility)
bench/              local benchmark harness (fetch data, evaluate, calibrate)
```

## License

MIT — see [LICENSE](LICENSE).
