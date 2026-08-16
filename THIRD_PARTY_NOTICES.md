# Third-party notices

Sero's own code is MIT-licensed (see [LICENSE](LICENSE)). It redistributes or
derives from the following third-party works.

## Model weights (converted to ONNX, redistributed via GitHub release)

| Model | Upstream | License |
|---|---|---|
| `ateeqq-siglip2` | [Ateeqq/ai-vs-human-image-detector](https://huggingface.co/Ateeqq/ai-vs-human-image-detector) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| `xrayon-convnextv2` | [xRayon/convnext-ai-images-detector](https://huggingface.co/xRayon/convnext-ai-images-detector) | [MIT](https://opensource.org/license/mit) |
| `communityforensics-vits` | [buildborderless/CommunityForensics-DeepfakeDet-ViT](https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT) | [MIT](https://opensource.org/license/mit) |
| `sieve-ft1-vits384` | [Phineas1500/sieve-ai-image-detector](https://github.com/Phineas1500/sieve-ai-image-detector) (FT1) | [MIT](https://opensource.org/license/mit) |

The ONNX files in the `models-v1` release are int8 dynamic quantizations of the
upstream PyTorch checkpoints, produced by the scripts in `tools/` (see README
"Reproducing the model conversion"). No changes were made to the trained
parameters other than format conversion and quantization.

- `Ateeqq/ai-vs-human-image-detector` — Copyright its authors, licensed under
  Apache-2.0. Per §4, this notice documents that the redistributed file is a
  converted (ONNX, int8-quantized) form of the original work.
- `xRayon/convnext-ai-images-detector` — Copyright its authors, licensed under
  MIT. Fine-tuned from
  [timm/convnextv2_base.fcmae_ft_in1k](https://huggingface.co/timm/convnextv2_base.fcmae_ft_in1k)
  (Apache-2.0).
- `buildborderless/CommunityForensics-DeepfakeDet-ViT` — Copyright its authors,
  licensed under MIT (ONNX export of the Community Forensics ViT-S/384
  detector). The redistributed file is an int8 dynamic quantization of the
  upstream ONNX export at revision `ac6ee457`.
- `Phineas1500/sieve-ai-image-detector` FT1 — Copyright © 2026 Sriram Kiron,
  licensed under MIT. FT1 is a ViT-S/384 fine-tuned from the Community
  Forensics checkpoint ([OwensLab/commfor-model-384](https://huggingface.co/OwensLab/commfor-model-384),
  MIT, Jeongsoo Park and Andrew Owens, CVPR 2025) on OpenFake training data
  with web-degradation augmentation. The redistributed file is a
  float16 → float32 → int8 conversion of the upstream `ft1_best_fp16.onnx`
  release artifact (source SHA-256 `87277637…`), produced by
  `tools/export_sieve_ft1.py`; no trained parameters were changed beyond
  numeric format. Sero uses it as one member of a larger ensemble with its own
  fusion calibration.

## Bundled runtime

| Component | Source | License |
|---|---|---|
| `extension/vendor/ort/` | [onnxruntime-web](https://github.com/microsoft/onnxruntime) 1.22 | [MIT](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) |
| `extension/vendor/c2pa/` | [c2pa-js](https://github.com/contentauth/c2pa-js) 0.30.17 (Content Authenticity Initiative), incl. `@contentauth/toolkit` WASM | [MIT](https://github.com/contentauth/c2pa-js/blob/main/LICENSE) |

## Benchmark data (not redistributed)

The local benchmark (`bench/`) downloads evaluation images at run time from
public datasets (OpenFake, MJHQ-30K, DiffusionDB, COCO, Food101); none of that
data is included in this repository or its releases.
