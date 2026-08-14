"""Manual ONNX export for models optimum can't handle, plus multi-class label maps.

- ateeqq-siglip2: SiglipForImageClassification via torch.onnx.export
- nyuad-vit: optimum export with realIndex (P(AI) = 1 - P(real))
"""
import json
import shutil
from pathlib import Path

import torch
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import AutoConfig, AutoImageProcessor, AutoModelForImageClassification

OUT = Path(__file__).resolve().parent.parent / "models_out"


def write_spec(dest, model_id, cfg, proc, ai_index=None, real_index=None):
    p = proc.to_dict()
    size = p.get("size") or {}
    if "height" in size:
        h, w = size["height"], size["width"]
    elif "shortest_edge" in size:
        h = w = size["shortest_edge"]
    else:
        h = w = 224
    resize_mode = "squash"
    if p.get("do_center_crop"):
        crop = p.get("crop_size") or {}
        h, w = crop.get("height", h), crop.get("width", w)
        resize_mode = "shortest_edge_center_crop"
    spec = {
        "key": dest.name,
        "source": model_id,
        "inputName": "pixel_values",
        "width": int(w),
        "height": int(h),
        "resizeMode": resize_mode,
        "rescale": p.get("rescale_factor", 1 / 255),
        "mean": p.get("image_mean", [0.5, 0.5, 0.5]),
        "std": p.get("image_std", [0.5, 0.5, 0.5]),
        "id2label": {int(k): v for k, v in cfg.id2label.items()},
        "resample": p.get("resample", 2),
    }
    if ai_index is not None:
        spec["aiIndex"] = ai_index
    if real_index is not None:
        spec["realIndex"] = real_index
    (dest / "config.json").write_text(json.dumps(spec, indent=2))
    return spec


def manual_export(key, model_id, ai_index):
    dest = OUT / key
    dest.mkdir(parents=True, exist_ok=True)
    print(f"=== {key}: {model_id} (manual)")
    model = AutoModelForImageClassification.from_pretrained(model_id)
    model.eval()
    cfg = AutoConfig.from_pretrained(model_id)
    proc = AutoImageProcessor.from_pretrained(model_id)
    spec = write_spec(dest, model_id, cfg, proc, ai_index=ai_index)

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return self.m(pixel_values=pixel_values).logits

    dummy = torch.randn(1, 3, spec["height"], spec["width"])
    fp32 = dest / "model.onnx"
    torch.onnx.export(
        Wrapper(model), (dummy,), str(fp32),
        input_names=["pixel_values"], output_names=["logits"],
        dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    int8 = dest / "model.int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)
    mb = lambda f: f.stat().st_size / 1e6
    print(f"    fp32 {mb(fp32):.1f} MB | int8 {mb(int8):.1f} MB | {spec['width']}x{spec['height']} | labels={spec['id2label']}")


def optimum_export_multiclass(key, model_id, real_index):
    from optimum.onnxruntime import ORTModelForImageClassification
    dest = OUT / key
    dest.mkdir(parents=True, exist_ok=True)
    print(f"=== {key}: {model_id} (optimum, realIndex={real_index})")
    model = ORTModelForImageClassification.from_pretrained(model_id, export=True)
    tmp = dest / "_hf"
    model.save_pretrained(tmp)
    shutil.copyfile(tmp / "model.onnx", dest / "model.onnx")
    quantize_dynamic(str(dest / "model.onnx"), str(dest / "model.int8.onnx"), weight_type=QuantType.QUInt8)
    cfg = AutoConfig.from_pretrained(model_id)
    proc = AutoImageProcessor.from_pretrained(model_id)
    spec = write_spec(dest, model_id, cfg, proc, real_index=real_index)
    shutil.rmtree(tmp, ignore_errors=True)
    mb = lambda f: (dest / f).stat().st_size / 1e6
    print(f"    fp32 {mb('model.onnx'):.1f} MB | int8 {mb('model.int8.onnx'):.1f} MB | labels={spec['id2label']}")


if __name__ == "__main__":
    # id2label: {0:'ai', 1:'hum'} -> aiIndex 0
    manual_export("ateeqq-siglip2", "Ateeqq/ai-vs-human-image-detector", ai_index=0)
    # id2label: {0:'dalle', 1:'real', 2:'sd'} -> realIndex 1
    optimum_export_multiclass("nyuad-vit", "NYUAD-ComNets/NYUAD_AI-generated_images_detector", real_index=1)
    print("done")
