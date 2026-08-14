# Third-party notices

Sero's own code is MIT-licensed (see [LICENSE](LICENSE)). It redistributes or
derives from the following third-party works.

## Model weights (converted to ONNX, redistributed via GitHub release)

| Model | Upstream | License |
|---|---|---|
| `ateeqq-siglip2` | [Ateeqq/ai-vs-human-image-detector](https://huggingface.co/Ateeqq/ai-vs-human-image-detector) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| `xrayon-convnextv2` | [xRayon/convnext-ai-images-detector](https://huggingface.co/xRayon/convnext-ai-images-detector) | [MIT](https://opensource.org/license/mit) |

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

## Bundled runtime

| Component | Source | License |
|---|---|---|
| `extension/vendor/ort/` | [onnxruntime-web](https://github.com/microsoft/onnxruntime) 1.22 | [MIT](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) |

## Benchmark data (not redistributed)

The local benchmark (`bench/`) downloads evaluation images at run time from
public datasets (OpenFake, MJHQ-30K, DiffusionDB, COCO, Food101); none of that
data is included in this repository or its releases.
