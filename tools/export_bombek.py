"""Export Bombek1/ai-image-detector-siglip-dinov2 (MIT, OpenFake-trained incl. Flux) to ONNX.

Custom dual-backbone model: SigLIP2-SO400M-patch14-384 + DINOv2-L-patch14@392 with
LoRA adapters and an MLP head on concatenated pooled features. We rebuild the module
graph exactly as the repo's model.py does, load the checkpoint, merge LoRA into the
base weights, and export a single-input wrapper that takes raw 0..1 pixels at 392x392
and performs both normalizations (and the 392->384 resize for SigLIP) in-graph.

Output logits are [0, z] so downstream softmax yields [1-p, p] with p = sigmoid(z).
"""
import json
import math
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import quantize_dynamic, QuantType
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, SiglipVisionModel

REPO = "Bombek1/ai-image-detector-siglip-dinov2"
OUT = Path(__file__).resolve().parent.parent / "models_out" / "bombek-siglip-dinov2"
OUT.mkdir(parents=True, exist_ok=True)


class LoRALinear(nn.Module):
    def __init__(self, original: nn.Linear, rank: int, alpha: float, dropout: float = 0.1):
        super().__init__()
        self.original = original
        self.scaling = alpha / rank
        self.lora_A = nn.Linear(original.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, original.out_features, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.original(x) + self.lora_B(self.lora_A(self.dropout(x))) * self.scaling

    def merged(self) -> nn.Linear:
        w = self.original.weight.data + (self.lora_B.weight @ self.lora_A.weight) * self.scaling
        lin = nn.Linear(self.original.in_features, self.original.out_features,
                        bias=self.original.bias is not None)
        lin.weight.data = w
        if self.original.bias is not None:
            lin.bias.data = self.original.bias.data
        return lin


class ClassificationHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 512, dropout: float = 0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        return self.head(x).squeeze(-1)


class EnsembleAIDetector(nn.Module):
    def __init__(self, siglip_model_name: str, dinov2_model_name: str, image_size: int = 392):
        super().__init__()
        cfg = AutoConfig.from_pretrained(siglip_model_name)
        vision_cfg = getattr(cfg, "vision_config", cfg)
        self.siglip = SiglipVisionModel(vision_cfg)  # config-only: weights come from the checkpoint
        self.siglip_dim = self.siglip.config.hidden_size
        self.dinov2 = timm.create_model(dinov2_model_name, pretrained=False,
                                        num_classes=0, img_size=image_size)
        self.dinov2_dim = self.dinov2.num_features
        self.classifier = ClassificationHead(self.siglip_dim + self.dinov2_dim)

    def forward(self, siglip_pixels, dinov2_pixels):
        siglip_features = self.siglip(pixel_values=siglip_pixels).pooler_output
        dinov2_features = self.dinov2(dinov2_pixels)
        combined = torch.cat([siglip_features.float(), dinov2_features], dim=-1)
        return self.classifier(combined)


def build_and_load():
    ckpt_path = hf_hub_download(REPO, "pytorch_model.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = ckpt.get("config", {})
    print("checkpoint config:", {k: v for k, v in config.items() if not isinstance(v, dict)})

    model = EnsembleAIDetector(
        config.get("siglip_model", "google/siglip2-so400m-patch14-384"),
        config.get("dinov2_model", "vit_large_patch14_dinov2.lvd142m"),
        config.get("image_size", 392),
    )
    rank = config.get("lora_rank", 32)
    alpha = config.get("lora_alpha", 64)
    model.siglip = get_peft_model(model.siglip, LoraConfig(
        r=rank, lora_alpha=alpha, target_modules=["q_proj", "v_proj"],
        lora_dropout=config.get("lora_dropout", 0.1), bias="none"))
    for name, module in model.dinov2.named_modules():
        if hasattr(module, "qkv") and isinstance(module.qkv, nn.Linear):
            module.qkv = LoRALinear(module.qkv, rank, alpha, config.get("lora_dropout", 0.1))

    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    # tolerate only buffers that from_pretrained wouldn't persist; hard-fail on real weights
    bad_missing = [k for k in missing if "position_ids" not in k]
    if bad_missing or unexpected:
        raise SystemExit(f"state_dict mismatch\nmissing: {bad_missing}\nunexpected: {unexpected}")

    # merge LoRA back into base weights for a clean export graph
    model.siglip = model.siglip.merge_and_unload()
    for name, module in model.dinov2.named_modules():
        if hasattr(module, "qkv") and isinstance(module.qkv, LoRALinear):
            module.qkv = module.qkv.merged()

    model = model.float().eval()
    return model, config


class ExportWrapper(nn.Module):
    """Single input: (B,3,392,392) raw pixels in [0,1]."""
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer("din_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("din_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        din = (x - self.din_mean) / self.din_std
        sig = F.interpolate(x, size=(384, 384), mode="bicubic", align_corners=False)
        sig = (sig - 0.5) / 0.5
        z = self.m(sig, din)
        return torch.stack([torch.zeros_like(z), z], dim=1)  # softmax -> [1-p, p]


def main():
    model, config = build_and_load()
    wrapper = ExportWrapper(model).eval()

    size = config.get("image_size", 392)
    dummy = torch.rand(1, 3, size, size)
    with torch.no_grad():
        ref = wrapper(dummy)
    print("sanity logits:", ref.tolist())

    fp32 = OUT / "model.onnx"
    torch.onnx.export(
        wrapper, (dummy,), str(fp32),
        input_names=["pixel_values"], output_names=["logits"],
        dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    int8 = OUT / "model.int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8,
                     use_external_data_format=False)

    spec = {
        "key": "bombek-siglip-dinov2",
        "source": REPO,
        "inputName": "pixel_values",
        "width": size,
        "height": size,
        "resizeMode": "squash",
        "rescale": 1 / 255,
        "mean": [0.0, 0.0, 0.0],
        "std": [1.0, 1.0, 1.0],
        "id2label": {0: "real", 1: "ai"},
        "aiIndex": 1,
        "resample": 3,
    }
    (OUT / "config.json").write_text(json.dumps(spec, indent=2))

    # parity check: int8 onnx vs torch on the same input
    import onnxruntime as ort_rt
    sess = ort_rt.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"pixel_values": dummy.numpy()})[0]
    print("torch z:", float(ref[0, 1]), "| int8 onnx z:", float(out[0, 1]))
    mb = lambda f: f.stat().st_size / 1e6
    ext = sum(p.stat().st_size for p in OUT.glob("model.onnx*")) / 1e6
    print(f"fp32 {ext:.1f} MB (incl. external data) | int8 {mb(int8):.1f} MB")


if __name__ == "__main__":
    main()
