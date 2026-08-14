"""Export xRayon/convnext-ai-images-detector (MIT, ConvNeXtV2-base 256) to ONNX."""
import json
from pathlib import Path

import timm
import torch
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import quantize_dynamic, QuantType

OUT = Path(__file__).resolve().parent.parent / "models_out" / "xrayon-convnextv2"
OUT.mkdir(parents=True, exist_ok=True)

ckpt_path = hf_hub_download(
    "xRayon/convnext-ai-images-detector",
    "AI Images Detector/checkpoints/checkpoint_phase2.pth",
)
model = timm.create_model("convnextv2_base", pretrained=False, num_classes=2)
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["model"])
model.eval()

dummy = torch.randn(1, 3, 256, 256)
fp32 = OUT / "model.onnx"
torch.onnx.export(
    model, (dummy,), str(fp32),
    input_names=["pixel_values"], output_names=["logits"],
    dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17, dynamo=False,
)
int8 = OUT / "model.int8.onnx"
quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)

spec = {
    "key": "xrayon-convnextv2",
    "source": "xRayon/convnext-ai-images-detector",
    "inputName": "pixel_values",
    "width": 256,
    "height": 256,
    "resizeMode": "shortest_edge_center_crop",
    "shortestEdge": 288,
    "rescale": 1 / 255,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "id2label": {0: "real", 1: "fake"},
    "aiIndex": 1,
    "resample": 2,
}
(OUT / "config.json").write_text(json.dumps(spec, indent=2))
mb = lambda f: f.stat().st_size / 1e6
print(f"fp32 {mb(fp32):.1f} MB | int8 {mb(int8):.1f} MB")
