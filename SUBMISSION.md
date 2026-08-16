# Sero — Submission Description

## Tagline (one line)

Sero detects AI-generated images as you browse — entirely on your device, with real neural-network inference running inside Chrome.

## Short description (~100 words)

Sero is a Chrome extension that spots AI-generated images on any page you visit — with zero cloud. It runs a calibrated four-model ensemble of ONNX image classifiers directly in the browser via WebAssembly SIMD, plus on-device cryptographic verification of C2PA content credentials and a byte-level scan for XMP AI tags and Stable Diffusion/ComfyUI metadata. Every image gets a badge with a confidence score (`AI 87%` / `Real 92%`); likely-AI images can be auto-blurred. On 3,200 held-out images spanning two generator eras and four delivery pipelines, every slice clears 75% at the fixed 65% threshold — 98.0% on clean 2023-era generators, 89.5% on clean modern in-the-wild images, and 79.0% in the worst case (512px + JPEG q40). After a one-time model download it works fully offline — no APIs, no servers, no telemetry.

## Full description (~250 words)

AI-generated images are everywhere, and most detection tools ask you to upload images to someone's cloud. Sero takes the opposite approach: it brings the detector to you.

Sero is a Manifest V3 Chrome extension that analyzes every image on the pages you browse — including lazy-loaded and below-the-fold images — completely on-device. Detection combines two signals:

1. **Neural inference in the browser.** A calibrated four-model ensemble (SigLIP2, ConvNeXtV2, Community Forensics ViT-S/384, and Sieve FT1 ViT-S/384 detectors) runs through onnxruntime-web using multithreaded WebAssembly SIMD. No GPU or native code required — real deep-learning inference inside a browser tab.
2. **Verified provenance.** C2PA content credentials are checked *cryptographically* on-device with the Content Authenticity Initiative's own library — not string-matched — so a signed generative claim is decisive while a forged or unverifiable one is ignored. Plus a byte-level scan for XMP tags, Stable Diffusion / ComfyUI / NovelAI PNG chunks, and camera EXIF.

Each analyzed image gets a visible badge with a calibrated confidence score, and machine-readable attributes (`data-sero-ai-prob`, `data-sero-verdict`) that other tools can build on. Images above the confidence threshold (default 65%, adjustable) can be badged or badged + blurred — click to reveal. A terminal-styled popup shows per-page stats and settings.

The ensemble and its fusion were fitted across two disjoint image domains crossed with four web-delivery pipelines, optimizing the **worst** slice rather than the average, and validated leave-one-slice-out. On 3,200 held-out images the shipped extension clears 75% on every slice: **98.0%** clean 2023-era, **89.5%** clean modern in-the-wild, **79.0%** worst case (512px + JPEG q40), mean **87.5%** — all measured through the packaged extension in Chrome, not a notebook.

Privacy is structural, not a policy: after the one-time verified model download, Sero contacts no servers of its own. Image bytes never leave the browser. MIT licensed, reproducible model exports, Puppeteer E2E tests included.

## Built with (tech list)

Chrome Extensions (Manifest V3) · onnxruntime-web (WASM SIMD, multithreaded) · ONNX · SigLIP2 · ConvNeXtV2 · Community Forensics ViT · Sieve FT1 · C2PA verification (c2pa-js) · XMP metadata parsing · OPFS model storage · JavaScript · Python (model export + benchmark) · Puppeteer (E2E)
