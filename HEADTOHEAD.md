# Cross-domain, cross-pipeline benchmark

Browser-local AI-image detectors tend to publish one number on one clean
dataset. Two things break that number in practice:

1. **Generator era.** Much published evidence uses GenImage-derived data, whose
   AI images come from 2023-era generators (ADM, BigGAN, GLIDE, SD1.5, VQDM,
   Wukong). Detectors fitted there often collapse on current generators.
2. **Delivery.** Images on a webpage have been through a CMS, a resize and a
   re-encode. The forensic traces these classifiers read are exactly what those
   steps destroy, so accuracy on pristine dataset files overstates real
   browsing accuracy.

So every detector here is measured on **both** generator eras crossed with
**four delivery pipelines** — eight slices, 400 balanced images each (200 AI /
200 real), all at the same fixed 0.65 threshold.

- **Set A — Tiny-GenImage** (`TheKernel01/Tiny-GenImage`, `validation/0`):
  2023-era generators.
- **Set B — OpenFake test** (`ComplexDataLab/OpenFakeTiny`, 100 core + 100
  reddit per class): z-image-turbo, flux.2-klein-9b, gpt-image-1.5,
  midjourney-7, veo-3, seedream, recraft-v3 and other 2025–26 generators, plus
  in-the-wild AI and real images from Reddit.
- **Delivery pipelines:** clean · JPEG q60 · ≤512 px + JPEG q40 · ≤1024 px +
  WebP q80 (`bench/degrade.py`, deterministic).

Sero is scored through the packaged extension in Chrome for Testing
(`bench/sero-folder-bench.mjs`) — the same code path that runs when you browse.
The comparison detector is the strongest competing submission measured: a
ViT-S/384 fine-tuned on the OpenFake training subset, run with its own shipped
weights (hash-verified against its published SHA-256), its own preprocessing
and its own decision rule. It is anonymized here; this document is about
whether the approach holds up, not about who wrote it.

## Results (balanced accuracy @ 0.65, held out)

| Delivery condition | Sero — Set A | Sero — Set B | Comparison — Set A | Comparison — Set B |
| --- | ---: | ---: | ---: | ---: |
| Clean | **98.0%** | 89.5% | 88.0% | **91.2%** |
| JPEG q60 | **85.8%** | 89.8% | 71.0% | **91.0%** |
| ≤512 px + JPEG q40 | **79.0%** | **86.0%** | 69.2% | 85.5% |
| ≤1024 px + WebP q80 | **89.3%** | 82.5% | 78.8% | **87.8%** |

| | Worst slice | Mean | Slices ≥ 75% |
| --- | ---: | ---: | ---: |
| **Sero (four-model ensemble)** | **79.0%** | **87.5%** | **8 / 8** |
| Comparison submission | 69.2% | 82.8% | 6 / 8 |

Read honestly:

- **Sero wins five of eight slices, the worst-case by ~10 points, and the mean
  by ~5.** It is the only one of the two that clears the 75% bar on every
  condition tested.
- **The comparison detector wins three slices**, all on modern in-the-wild
  images (clean, JPEG q60, WebP q80), by 1.5–5.3 points. It is fine-tuned on
  that data family, so Set B is its home turf — and on its home turf it is
  genuinely very good.
- **Its weakness is the older generator era under degradation** (71.0% and
  69.2%), which is the mirror image of the failure mode that sinks
  GenImage-fitted detectors on modern images. Breadth of training data is what
  separates the two, and an ensemble spanning several training corpora is what
  buys the floor.
- Sero ships that fine-tuned detector as **one of its four members** (MIT, with
  attribution in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)); the gain
  over it comes from fusing it with three differently-trained models and
  fitting the fusion for worst-slice performance.

Earlier Sero versions, same held-out sets, for reference: v0.1 (two models)
86.5% / 81.0% clean; v0.2 (three models) 95.5% / 83.3% clean.

## Method notes

Fitting used 2,400 calibration images drawn with a different sampler seed
(7654321 vs the evaluation sets' 1234567), so all 3,200 evaluation images were
unseen by the fit; the sampler's `--exclude <eval-manifest…>` flag now
additionally enforces row-level disjointness for any refit rather than relying
on seed separation alone. The fusion is a linear stacker over per-model logits whose
objective is the worst slice; leave-one-slice-out validation (fit on seven,
score the eighth) chose the member subset — four members scored 76.7% worst
held-out against 76.0% for the best three-member subset.

One caveat on the comparison numbers: its published sealed-shard evidence
(91.3% clean) and Set B here are both close to its training distribution, so
its Set B column should be read as home-turf performance, exactly as Sero's
Set A column should be read as favourable to Sero's older members.

## Reproduce

```bash
node bench/sample-h2h.mjs tiny_genimage_val.parquet setA 200 tinygen
node bench/sample-h2h.mjs openfake_reddit_test.parquet setB-reddit 100 openfake
node bench/sample-h2h.mjs openfake_core_test.parquet setB-core 100 openfake
# merge setB-reddit + setB-core into setB/ai and setB/real (prefix r_/c_)

python bench/degrade.py setA jpeg60      # and web512, webp80; likewise setB
node bench/sero-folder-bench.mjs <set-folder>
```

Per-image scores for every run are written as JSON next to each set
(`--out` names the file explicitly). Sampler PRNG seed 1234567 for evaluation
sets; calibration sets use
`--seed 7654321 --exclude <eval-set>/manifest.json` for row-level
disjointness from the evaluation images.

The captures behind the table above are committed under
[`bench/captures/`](bench/captures/), together with the sampler's row-level
manifests. The full pipeline was regenerated from scratch on a second machine
(2026-08-17): all eight Sero slices reproduced to the decimal, and refitting
on the captures' raw scores re-derived the shipped ensemble configuration.
