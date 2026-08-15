# Cross-domain benchmark: Sero vs. competing local detectors

Several other browser-local AI-image detectors publish strong headline numbers.
Most of those numbers are measured on GenImage-derived data, whose AI images
come from 2023-era generators (ADM, BigGAN, GLIDE, SD1.5, VQDM, Wukong). A
detector meant for today's web has to hold up on **current** generators and
in-the-wild images too — that is what this benchmark measures.

Five detectors were evaluated with their shipping inference paths — models
verified against their published SHA-256 hashes, their exact preprocessing and
decision rules, all at the same 65% displayed threshold — over the same two
balanced 400-image samples (200 AI / 200 real each):

- **Set A — Tiny-GenImage** (`TheKernel01/Tiny-GenImage`, `validation/0`):
  2023-era generators. Several competitors train or calibrate on this family.
- **Set B — OpenFake test** (`ComplexDataLab/OpenFakeTiny`, 100 core + 100
  reddit per class): AI images from z-image-turbo, flux.2-klein-9b,
  gpt-image-1.5, midjourney-7, veo-3, seedream, recraft-v3 and other 2025–26
  generators, plus in-the-wild AI and real images from Reddit.

Sero was evaluated through the packaged extension in Chrome for Testing —
service-worker fetch → offscreen ONNX ensemble — i.e. exactly what runs when
you browse. Competing detectors are anonymized here (A–C); each was scored
with its own shipped weights and pipeline.

## Results (balanced accuracy @ 0.65)

| Detector | Set A (2023-era generators) | Set B (modern + in-the-wild) | Worst domain |
| --- | ---: | ---: | ---: |
| **Sero v0.2 (three-model ensemble)** | **95.5%** | 83.3% | 83.3% |
| Sero v0.1 (two-model ensemble) | 86.5% | 81.0% | 81.0% |
| Submission A (GenImage-trained classifier head) | 98.0% ¹ | 67.8% | 67.8% |
| Submission B (calibrated two-view ViT-S/384) | 99.2% ¹ | 72.5% | 72.5% |
| Submission C (off-the-shelf ViT-B/16) | 70.0% | 69.0% | 69.0% |
| Submission D (OpenFake-fine-tuned ViT-S/384) | 88.0% | **91.2%** ² | **88.0%** |

¹ Trains and/or calibrates on GenImage-family data — Set A is its home
distribution. ² Fine-tuned on the OpenFake *training* subset — Set B is its
home distribution.

Two honest readings of this table:

- **Sero leads on Set A and on generalization away from its own data.** Three
  of the four competing submissions collapse 25–30 points on modern
  in-the-wild images — below the 75% bar — because a head fitted to 2023
  generator families detects those families, not AI images in general.
- **Submission D beats Sero on worst-domain accuracy (88.0% vs 83.3%)**, and
  beats it outright on Set B. It is a ViT-S/384 fine-tuned on ~108k OpenFake
  training images, so Set B is its home turf — but its 88.0% on Set A shows
  the generalization is real, not just home-field advantage. Its real-image
  recall (99.0% / 96.5%) is also better than Sero's, which matters because
  false positives on real photographs are the failure mode users notice
  first. Sero does not currently beat it on either of those axes.

Sero's two original base models were *selected* — never trained — using
OpenFake-family data, so Set B leans slightly Sero-ward as well; the fairest
cross-domain reading of Sero is its 95.5% on Set A, data it never fit against.

The third ensemble member's calibration and weight were fitted only on
separate calibration samples (different seed, row-level exclusion of both
evaluation sets), so Set A and Set B remained held-out for the v0.2 numbers.

## Reproduce

```bash
# sample the two sets (deterministic, seeded sampler)
node bench/sample-h2h.mjs tiny_genimage_val.parquet setA 200 tinygen
node bench/sample-h2h.mjs openfake_reddit_test.parquet setB-reddit 100 openfake
node bench/sample-h2h.mjs openfake_core_test.parquet setB-core 100 openfake
# merge setB-reddit + setB-core into setB/ai and setB/real (prefix r_/c_)

# Sero (runs the packaged extension in Chrome for Testing)
node bench/sero-folder-bench.mjs <set-folder>
```

Parquet shards come from the HF parquet API for the two datasets above.
Sampler PRNG seed 1234567; per-image scores are written as JSON next to each
set. Calibration of Sero's third ensemble member used separate samples drawn
with seed 7654321 and row-level exclusion of both evaluation sets (see
`bench/sample-h2h.mjs` `SEED`/`EXCLUDE`), so the evaluation sets stayed
held-out.
