# Benchmark capture artifacts

Per-image scores behind the numbers in the top-level README and
[HEADTOHEAD.md](../../HEADTOHEAD.md), captured through the packaged extension
(`bench/sero-folder-bench.mjs`) in Chrome for Testing. Committed so the
published table and the ensemble fit are reproducible from a fresh clone
without re-downloading ~2 GB of dataset shards.

## Layout

- `setA*/sero-results.json` — evaluation captures, Tiny-GenImage (2023-era
  generators), 400 images per slice (200 AI / 200 real).
- `setB*/sero-results.json` — evaluation captures, OpenFake modern +
  in-the-wild (`r_` reddit / `c_` core prefixes), 400 per slice.
- `cal*/passive4.json` — calibration captures for the stacker fit, 300 per
  slice. `bench/fit-stack.py` and `bench/loco.py` glob these; both run
  directly from this directory.
- `*/manifest.json` — the sampler's row-level provenance: parquet row index
  and generator per image, plus a trailer recording the PRNG seed and source
  shard.

Each capture row carries `prob` (fused, calibrated), `perModel` (calibrated
per member), `perModelRaw` (raw per member — the only field fits may use),
`ms`, and the ground-truth `label`.

## Provenance

Sources: `TheKernel01/Tiny-GenImage` `data/validation-00000-of-00004.parquet`;
`ComplexDataLab/OpenFakeTiny` `core/test-00000-of-00001.parquet` and
`reddit/test-00000-of-00001.parquet`.

```bash
# evaluation sets — seed 1234567 (the published protocol)
node bench/sample-h2h.mjs tinygen_val0.parquet setA 200 tinygen
node bench/sample-h2h.mjs openfake_reddit_test.parquet setB-reddit 100 openfake
node bench/sample-h2h.mjs openfake_core_test.parquet setB-core 100 openfake
# merge setB-reddit + setB-core into setB/ with r_/c_ prefixes

# calibration sets — seed 7654321, row-level disjoint from evaluation
node bench/sample-h2h.mjs tinygen_val0.parquet calA 150 tinygen \
  --seed 7654321 --exclude setA/manifest.json
node bench/sample-h2h.mjs openfake_reddit_test.parquet calB-reddit 75 openfake \
  --seed 7654321 --exclude setB-reddit/manifest.json
node bench/sample-h2h.mjs openfake_core_test.parquet calB-core 75 openfake \
  --seed 7654321 --exclude setB-core/manifest.json

# delivery variants, then score every folder through the extension
python bench/degrade.py <set> jpeg60   # and web512, webp80
node bench/sero-folder-bench.mjs <evalslice>
node bench/sero-folder-bench.mjs <calslice> --out <calslice>/passive4.json
```

## Independent reproduction (2026-08-17)

These captures were regenerated from scratch on a second machine (fresh
parquet downloads, seeded resampling, extension build from this repo). All
eight evaluation slices matched the published table to the decimal:

| Slice | clean | jpeg60 | web512 | webp80 |
| --- | ---: | ---: | ---: | ---: |
| Set A (Tiny-GenImage) | 98.0 | 85.8 | 79.0 | 89.3 |
| Set B (OpenFake) | 89.5 | 89.8 | 86.0 | 82.5 |

Refitting the stacker on these captures' **raw** scores (row-disjoint
calibration data) re-derives the shipped configuration: the four-member
subset wins both the in-sample ranking and leave-one-slice-out (worst
held-out 76.3% vs 76.7% originally published), with coefficients within
noise of the shipped manifest — fusionBias 11.379 vs 11.4462; per-member
`a` 0.093 / 0.710 / 0.843 / 1.048 vs 0.102 / 0.7015 / 0.8451 / 1.0465.

## Verify

```bash
cd bench/captures
python ../fit-stack.py   # subset ranking + manifest-ready coefficients
python ../loco.py        # leave-one-slice-out subset validation
```
