# Sero — Submission Description

## Tagline (one line)

Sero detects AI-generated images as you browse — entirely on your device, with real neural-network inference running inside Chrome.

## Short description (~100 words)

Sero is a Chrome extension that spots AI-generated images on any page you visit — with zero cloud. It runs a calibrated three-model ensemble of ONNX image classifiers (SigLIP2 + ConvNeXtV2 + Community Forensics ViT) directly in the browser via WebAssembly SIMD, plus a byte-level provenance scan for C2PA manifests, XMP AI tags, and Stable Diffusion/ComfyUI metadata. Every image gets a badge with a confidence score (`AI 87%` / `Real 92%`); likely-AI images can be auto-blurred. On held-out cross-domain benchmarks the shipped extension reaches 95.5% balanced accuracy on GenImage-era generators and 83.3% on modern in-the-wild images at the fixed 65% threshold. After a one-time model download it works fully offline — no APIs, no servers, no telemetry.

## Full description (~250 words)

AI-generated images are everywhere, and most detection tools ask you to upload images to someone's cloud. Sero takes the opposite approach: it brings the detector to you.

Sero is a Manifest V3 Chrome extension that analyzes every image on the pages you browse — including lazy-loaded and below-the-fold images — completely on-device. Detection combines two signals:

1. **Neural inference in the browser.** A calibrated three-model ensemble (SigLIP2, ConvNeXtV2, and Community Forensics ViT-S/384 detectors) runs through onnxruntime-web using multithreaded WebAssembly SIMD. No GPU or native code required — real deep-learning inference inside a browser tab.
2. **Provenance scanning.** A byte-level scan of each image for C2PA content credentials, XMP `trainedAlgorithmicMedia` tags, Stable Diffusion / ComfyUI / NovelAI PNG chunks, and camera EXIF.

Each analyzed image gets a visible badge with a calibrated confidence score, and machine-readable attributes (`data-sero-ai-prob`, `data-sero-verdict`) that other tools can build on. Images above the confidence threshold (default 65%, adjustable) can be badged or badged + blurred — click to reveal. A terminal-styled popup shows per-page stats and settings.

The ensemble and its calibration were selected on local benchmarks spanning two disjoint domains (GenImage-era generators and modern in-the-wild web images) with proper train/validation/holdout separation. On untouched held-out sets the shipped extension scores **95.5% balanced accuracy on GenImage-era generators and 83.3% on modern in-the-wild images** at the fixed 65% threshold — measured through the packaged extension, not a notebook.

Privacy is structural, not a policy: after the one-time verified model download, Sero contacts no servers of its own. Image bytes never leave the browser. MIT licensed, reproducible model exports, Puppeteer E2E tests included.

## Built with (tech list)

Chrome Extensions (Manifest V3) · onnxruntime-web (WASM SIMD, multithreaded) · ONNX · SigLIP2 · ConvNeXtV2 · Community Forensics ViT · C2PA/XMP metadata parsing · OPFS model storage · JavaScript · Python (model export + benchmark) · Puppeteer (E2E)
