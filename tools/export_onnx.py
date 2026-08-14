"""Export candidate AI-image-detector models from Hugging Face to ONNX (fp32 + dynamic int8).

Usage: python tools/export_onnx.py [model_key ...]
Outputs to models_out/<key>/{model.onnx, model.int8.onnx, config.json}
"""
import json
import shutil
import sys
from pathlib import Path

from optimum.onnxruntime import ORTModelForImageClassification
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import AutoConfig, AutoImageProcessor

OUT = Path(__file__).resolve().parent.parent / "models_out"

CANDIDATES = {
    "ateeqq-siglip2": "Ateeqq/ai-vs-human-image-detector",
    "haywoodsloan-swinv2": "haywoodsloan/ai-image-detector-dev-deploy",
    "organika-swin": "Organika/sdxl-detector",
    "nyuad-vit": "NYUAD-ComNets/NYUAD_AI-generated_images_detector",
}

# Which label string means "AI-generated" for each model (lowercased substring match)
AI_LABEL_HINTS = ("ai", "artificial", "fake", "generated", "synthetic")


def export(key: str, model_id: str) -> None:
    dest = OUT / key
    dest.mkdir(parents=True, exist_ok=True)
    print(f"=== {key}: {model_id}")

    model = ORTModelForImageClassification.from_pretrained(model_id, export=True)
    tmp = dest / "_hf"
    model.save_pretrained(tmp)

    onnx_src = tmp / "model.onnx"
    fp32 = dest / "model.onnx"
    shutil.copyfile(onnx_src, fp32)

    int8 = dest / "model.int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8,
                     extra_options={"EnableSubgraph": True})

    cfg = AutoConfig.from_pretrained(model_id)
    proc = AutoImageProcessor.from_pretrained(model_id)

    id2label = {int(k): v for k, v in cfg.id2label.items()}
    ai_index = None
    for i, lbl in id2label.items():
        if any(h in lbl.lower() for h in AI_LABEL_HINTS):
            ai_index = i
            break
    if ai_index is None:
        raise RuntimeError(f"could not identify AI label among {id2label}")

    p = proc.to_dict()
    size = p.get("size") or {}
    if "height" in size:
        h, w = size["height"], size["width"]
    elif "shortest_edge" in size:
        h = w = size["shortest_edge"]
    else:
        h = w = 224
    mean = p.get("image_mean", [0.5, 0.5, 0.5])
    std = p.get("image_std", [0.5, 0.5, 0.5])
    resize_mode = "squash"
    if p.get("do_center_crop"):
        crop = p.get("crop_size") or {}
        h, w = crop.get("height", h), crop.get("width", w)
        resize_mode = "shortest_edge_center_crop"

    spec = {
        "key": key,
        "source": model_id,
        "inputName": "pixel_values",
        "width": int(w),
        "height": int(h),
        "resizeMode": resize_mode,
        "rescale": p.get("rescale_factor", 1 / 255),
        "mean": mean,
        "std": std,
        "id2label": id2label,
        "aiIndex": ai_index,
        "resample": p.get("resample", 2),
    }
    (dest / "config.json").write_text(json.dumps(spec, indent=2))
    shutil.rmtree(tmp, ignore_errors=True)
    mb = lambda f: f.stat().st_size / 1e6
    print(f"    fp32 {mb(fp32):.1f} MB | int8 {mb(int8):.1f} MB | input {w}x{h} | ai={id2label[ai_index]!r}({ai_index}) labels={id2label}")


if __name__ == "__main__":
    keys = sys.argv[1:] or list(CANDIDATES)
    for k in keys:
        try:
            export(k, CANDIDATES[k])
        except Exception as e:
            print(f"!!! {k} failed: {e}")
    print("done")
