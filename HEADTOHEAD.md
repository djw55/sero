# Head-to-head: Sero vs. other bounty submissions

[Proofmark](https://github.com/Dyno-man/Dino-ImageGen-Ext) reports 94.6% clean /
91.4% web-stress balanced accuracy. Those numbers are real, but they are measured
on [Tiny-GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) — a
GenImage derivative whose AI images come from 2023-era generators (ADM, BigGAN,
GLIDE, Midjourney v5, SD1.5, VQDM, Wukong). Its classifier head was also trained
on that distribution. The question that matters for a detector meant for today's
web is: what happens on images from **current** generators, in the wild?

To answer it, both detectors were run — actual shipping inference paths, same
machine, same 65% displayed threshold — over the same two balanced 400-image
samples (200 AI / 200 real each):

- **Set A — Tiny-GenImage** (`validation/0` shard): Proofmark's data family.
  AI images from ADM, BigGAN, GLIDE, Midjourney, SD1.5, VQDM, Wukong.
- **Set B — OpenFake test** ([ComplexDataLab/OpenFakeTiny](https://huggingface.co/datasets/ComplexDataLab/OpenFakeTiny),
  100 core + 100 reddit per class): Sero's data family. AI images from
  z-image-turbo, flux.2-klein-9b, gpt-image-1.5, midjourney-7, veo-3, seedream,
  recraft-v3 and other 2025–26 generators, plus in-the-wild AI images scraped
  from Reddit; real images include in-the-wild web photos.

Proofmark was evaluated with its own `npm run benchmark` CLI (model weights
SHA-256-verified against its release lock). Sero was evaluated through the
packaged extension in Chrome for Testing — service-worker fetch → offscreen
int8 ONNX ensemble — i.e. exactly what runs when you browse.

A third submission, [LocalLens](https://github.com/takhir-iota/locallens-ai-detector)
by @adilzhanovt, was added to the same protocol. It ships an unmodified
off-the-shelf HF model ([`delpot/steganograph-ia-detector`](https://huggingface.co/delpot/steganograph-ia-detector),
ViT-B/16); its published validation is a 31-image self-check (83.3%). The
`detector.onnx` inside its v1.0.0 release zip was verified against the SHA-256
in its own docs (`d81abb53…`) and run with its exact preprocessing (224×224,
mean/std 0.5) and decision rule (raw 0.5 cutoff = its displayed 65%).

## Results (balanced accuracy @ 0.65)

| Detector | Set A (Tiny-GenImage, 2023-era) | Set B (OpenFake, modern + in-the-wild) |
| --- | ---: | ---: |
| Proofmark webwild-v3 | **98.0%** (AI recall 99.0, real recall 97.0) | **67.8%** (AI recall 61.5, real recall 74.0) |
| Sero ensemble | **86.5%** (AI recall 81.5, real recall 91.5) | **81.0%** (AI recall 82.0, real recall 80.0) |
| LocalLens v1.0.0 | **70.0%** (AI recall 49.0, real recall 91.0) | **69.0%** (AI recall 63.5, real recall 74.5) |

Sero is the only submission of the three that clears the bounty's 75%
balanced-accuracy gate on **both** distributions.

Set B breakdown:

| Detector | OpenFake core (modern generators) | OpenFake reddit (in-the-wild) |
| --- | ---: | ---: |
| Proofmark | 74.0% | 61.5% |
| Sero | 85.0% | 77.0% |

## Reading the numbers fairly

- **Proofmark on its own distribution is excellent** (98.0% here; its sealed
  shard reports 94.6%). The protocol behind those numbers — locked manifests,
  sealed shard, published rejected runs — is genuinely good practice.
- **But it drops ~30 points off-distribution** (98.0 → 67.8), under the
  bounty's 75% gate: it misses 38.5% of modern AI images and flags 37% of
  real Reddit-era web photos as AI. A GenImage-trained head detects the
  *2023 generator families it saw*, not AI images in general.
- **Sero degrades gracefully both ways**: 86.5% on a distribution it never
  fit (clearing the 75% gate on the rival's home data, cold), 81.0% on its own.
- **Symmetric caveats**: this Set A shard is from the same Tiny-GenImage
  validation split Proofmark trained/calibrated on (its sealed number, 94.6%,
  is the honest home-turf figure; 98.0% is optimistic). Sero's two models were
  *selected* (never trained) using OpenFake-family data, so Set B leans
  Sero-ward too. The fair comparison is the off-diagonal: **Sero 86.5% on
  their data vs. Proofmark 67.8% on modern data**.

## Reproduce

```bash
# sample the two sets (deterministic, seeded) — see bench/sample-h2h.mjs
node bench/sample-h2h.mjs tiny_genimage_val.parquet setA 200 tinygen
node bench/sample-h2h.mjs openfake_reddit_test.parquet setB-reddit 100 openfake
node bench/sample-h2h.mjs openfake_core_test.parquet setB-core 100 openfake
# merge setB-reddit + setB-core into setB/ai and setB/real (prefix r_/c_)

# Sero (runs the packaged extension in Chrome for Testing)
node bench/sero-folder-bench.mjs <set-folder>

# Proofmark, from their repo at commit of 2026-08-14
npm ci && npm run model:download
npm run benchmark -- <set-folder> --quiet

# LocalLens: extract detector.onnx from the v1.0.0 release zip, verify its
# SHA-256 against docs/MODEL.md, then score with ViT preprocessing
# (224x224 bilinear, /255, mean/std 0.5, softmax, p(ai) >= 0.5)
```

Parquet shards: `TheKernel01/Tiny-GenImage` `default/validation/0`,
`ComplexDataLab/OpenFakeTiny` `core/test/0` + `reddit/test/0` (HF parquet API).
Sampler PRNG seed 1234567; per-image scores for all four runs are written as
JSON next to each set.
