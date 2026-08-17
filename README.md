# Sero — Local AI Image Detector for Chrome

Sero is a Manifest V3 Chrome extension that detects AI-generated images **entirely on your device**. It runs real ONNX neural-network inference inside the browser (WebAssembly SIMD, multithreaded via cross-origin isolation) plus a byte-level provenance scan (C2PA / XMP / generator metadata). No cloud APIs, no local servers, no telemetry — image data never leaves the browser.

- Every analyzed image gets a visible badge with a confidence score (`AI 87%` / `Real 92%`) and machine-readable attributes (`data-sero-ai-prob`, `data-sero-verdict`) on the `<img>` element.
- Images at or above the AI-confidence threshold (default **65%**) are flagged and optionally blurred (click the badge to reveal).
- All images on a page are analyzed automatically — including below-the-fold and background-tab images — viewport-first.
- C2PA content credentials are **cryptographically verified on-device**, not just string-matched, so a signed generative claim is decisive and a forged one is not.
- After the one-time model install, Sero works fully offline.

## How it works

| Stage | Where | What happens |
|---|---|---|
| Discovery | content script | Finds every `<img>` ≥ 64px, watches DOM mutations & lazy loads |
| Fetch | service worker | Downloads the image bytes using extension host permissions (no cookies) |
| Provenance scan | offscreen document | Byte-level scan for C2PA manifests, XMP `trainedAlgorithmicMedia`, Stable-Diffusion/ComfyUI/NovelAI PNG chunks, camera EXIF |
| Provenance verification | offscreen document | When a C2PA manifest is present, verify it cryptographically with the Content Authenticity Initiative's own library (offline) and read its `digitalSourceType` |
| Inference | offscreen document | ONNX image classifier(s) via onnxruntime-web (WASM SIMD, threaded); calibrated ensemble of logits |
| Verdict | content script | Badge + optional blur; confidence = calibrated P(AI-generated) |

The classifier ensemble is four models — a SigLIP2 detector, a ConvNeXtV2
detector, the Community Forensics ViT-S/384, and the Sieve FT1 ViT-S/384
(fine-tuned from Community Forensics on modern generators with web-degradation
augmentation) — all permissively licensed (see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)), int8-quantized, fused by
weighted logit averaging with per-model Platt calibration.

The first two members and their calibration were chosen on a 4,800-image local benchmark (OpenFake test splits incl. in-the-wild Reddit images, Midjourney MJHQ-30K, DiffusionDB, COCO, Food101) with web-realistic degradations (downsizing, JPEG/WebP recompression). The benchmark uses a three-way split: 50% fits the calibration, 25% ranks the candidate ensembles, and the winner is reported on the untouched remaining 25% — **85.6% balanced accuracy at the 0.65 threshold** (TPR 0.866 / TNR 0.845, AUC 0.922). Calibration maps the accuracy-optimal operating point exactly to the 65% displayed-confidence threshold. To reproduce, run the analysis with the candidate pool named explicitly (without arguments it consumes every local `bench/preds_*.csv`, so stale experimental prediction files could change the result):

```bash
.venv/Scripts/python bench/analyze.py ateeqq-siglip2 xrayon-convnextv2 nyuad-vit
```

The fourth member (and the fusion that combines all four) was fitted with a
linear stacker over per-model logits. Fitting data was 2,400 images drawn by a
seeded sampler, seed-disjoint from every evaluation set (the sampler's
`--exclude` flag additionally enforces row-level disjointness against the
evaluation manifests for any refit), spanning
two disjoint domains — GenImage-era generators (Tiny-GenImage) and modern
in-the-wild images (OpenFake) — each crossed with delivery pipelines
(clean, JPEG q60, ≤512 px + JPEG q40, WebP q80). The objective is the **worst**
slice, not the average, because a detector is judged on images that have been
through a CMS, and leave-one-slice-out validation (fit on seven slices, score
the eighth) chose the member subset.

Held-out results — 3,200 images the fit never saw, scored through the packaged
extension at the fixed 0.65 threshold:

| Delivery condition | Tiny-GenImage (2023-era) | OpenFake modern + in-the-wild |
| --- | ---: | ---: |
| Clean | **98.0%** | **89.5%** |
| JPEG q60 | 85.8% | 89.8% |
| ≤512 px + JPEG q40 | 79.0% | 86.0% |
| ≤1024 px + WebP q80 | 89.3% | 82.5% |

Worst slice **79.0%**, mean **87.5%**; all eight clear the 75% bar. Every
number is measured through the extension itself in Chrome for Testing
(`bench/sero-folder-bench.mjs`), not a Python approximation.

Engine latency on a desktop CPU (pure WASM, no GPU): **~1.0 s median per
image** single-stream for the full four-model ensemble; metadata-marked images
(C2PA / SD / ComfyUI chunks) short-circuit in a few milliseconds without
running the models, and results are cached by URL. One-time model download is
223 MB. See [HEADTOHEAD.md](HEADTOHEAD.md) for the same protocol applied to
competing local detectors.

Reproduce the fit: the per-image captures behind every number above are
committed under [`bench/captures/`](bench/captures/) with row-level sampler
manifests — `cd bench/captures && python ../fit-stack.py` re-derives the
shipped configuration from a fresh clone (independently verified on a second
machine; all eight slices matched to the decimal). To regenerate from the
source datasets instead: `bench/sample-h2h.mjs` draws the sets,
`bench/degrade.py` builds the delivery variants,
`bench/sero-folder-bench.mjs --out cal<slice>/passive4.json` captures
per-model scores for each slice (the fit scripts glob
`cal*/passive4*.json`), `bench/fit-stack.py` fits the stacker and
`bench/loco.py` runs the leave-one-slice-out check.
Fits must use the `perModelRaw` scores the engine reports — fitting against
already-calibrated scores and installing the result as a replacement silently
drops the calibration in effect at capture time. The fit scripts now refuse
captures that lack raw scores rather than silently falling back. The fitted
intercept is stored as a top-level `fusionBias` in `models/manifest.json`
(not folded into any member's calibration), so a member that fails to load
abstains without dragging the operating point.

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
.venv/Scripts/python tools/export_communityforensics.py  # Community Forensics ViT-S/384
.venv/Scripts/python tools/export_sieve_ft1.py           # Sieve FT1 (fp16 -> fp32 -> int8)
npm run stage-models                            # copy exported weights into the extension
```

## Install

1. Open `chrome://extensions`
2. Enable **Developer mode** (top right)
3. **Load unpacked** → select the `extension/` folder
4. The setup tab verifies (or downloads) the model weights and warms up the engine — wait for the green "Ready".
5. Browse. Badges appear on analyzed images; the toolbar popup shows per-page stats, threshold, and blur settings.

Optional: enable "Allow access to file URLs" in the extension details if you want `file://` pages analyzed.

## Verified provenance

Most detectors in this space treat metadata as a hint: they search the raw
bytes for a marker such as `trainedAlgorithmicMedia` and trust whatever they
find. That is forgeable by writing one string into any file, and it cannot
distinguish a signed camera capture from a signed generative render.

Sero verifies instead. When the byte scan sees a C2PA marker, the manifest is
checked with [c2pa-js](https://github.com/contentauth/c2pa-js) (MIT, the
Content Authenticity Initiative reference implementation) inside the offscreen
document, and the IPTC `digitalSourceType` assertion decides the outcome:

| Manifest says | Sero does | Why |
|---|---|---|
| `trainedAlgorithmicMedia` / `compositeWith…`, signature valid | reports AI, 0.99, skips inference | nobody forges a manifest accusing their own image of being generated |
| `digitalCapture` / film, signature valid | real-leaning prior (−1.5 logits, applied only when the ensemble is below 90%), still runs the models | without a trust list a signature proves consistency, not signer identity — a self-signed "shot on a camera" claim must not launder a generated image, and must never override a confident AI verdict |
| `algorithmicMedia` | runs the models normally | procedural output (a gradient, a chart, a CGI render) is not what this detector reports |
| signature invalid, or manifest unreadable | runs the models normally | an unverifiable manifest is treated as absent, never as evidence |

When a manifest is present but does not verify, the byte scanner's
C2PA-derived markers (`trainedAlgorithmicMedia` and friends *inside the
manifest bytes*) are suppressed too — otherwise writing that one string into
any file would still force an AI verdict through the back door, which is
exactly the forgeable shortcut verification exists to close. Generator
metadata that is independent of C2PA (Stable Diffusion `parameters` chunks,
ComfyUI workflows) still short-circuits, since it is a different signal, not
a failed manifest re-read. A generative claim in a *valid* manifest also
takes precedence over any capture claim in the same manifest, regardless of
assertion order.

Remote manifest fetching and OCSP are **disabled explicitly** — the SDK enables
both by default, and either would be a network call after setup. This is
enforced by a test rather than a promise: `node bench/offline-audit.mjs <dir>`
records every request from every attachable extension context — pages, the
service worker, the offscreen document, and worker threads (the C2PA worker,
ort-web's WASM thread pool) — while analyzing a folder and
fails if anything but the image URLs themselves is contacted.

## Evaluation notes

- Confidence displayed is calibrated **P(AI-generated)**; an image counts as "AI" when `confidence ≥ 0.65` (the popup slider changes only the UI flagging, not the reported score).
- Machine-readable results per image: `img.dataset.seroAiProb` (0–1 string), `img.dataset.seroVerdict` (`ai`/`real`).
- After the initial weight download the extension contacts no servers of its own — no cloud APIs, no telemetry. To analyze a page it re-fetches each image once from its original host (cookie-less, via the service worker); image bytes never go anywhere else.
- Images inside iframes are analyzed too (the content script runs in all frames); the toolbar badge aggregates across frames.
- Transient failures self-heal: an image whose analysis errors (engine cold start, fetch hiccup) is retried up to twice by the background sweep. If the largest `srcset` candidate fails to fetch, the rendered source is tried before falling back to canvas extraction.
- The engine degrades instead of dying: if an ensemble member fails to load or errors at inference, it abstains (the fitted intercept and the other members keep working) rather than taking the whole detector down.
- Known coverage limit: images that require cookies/authentication to fetch fall back to canvas pixel extraction, which only works when the image is same-origin or CORS-readable; otherwise the image is marked `data-sero-error` rather than misclassified.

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

## Testing

`npm test` runs the Puppeteer end-to-end test: it loads the unpacked extension in Chrome for Testing (auto-discovered from the puppeteer cache, or set `CHROME_PATH`), serves a local page, and verifies cold analysis, warm-cache re-analysis, and re-analysis after dynamic `src` swaps.

## License

MIT — see [LICENSE](LICENSE). Redistributed model weights and the bundled
onnxruntime-web runtime are covered by their own permissive licenses — see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
