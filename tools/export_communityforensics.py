"""Reproduce the communityforensics-vits int8 ONNX from the pinned upstream export.

Downloads the MIT-licensed Community Forensics ViT-S/384 ONNX export at a
pinned revision, verifies its SHA-256, and produces the int8 dynamic
quantization shipped in the models-v1 release.

Usage: python tools/export_communityforensics.py
Requires: pip install onnx onnxruntime requests
"""
import hashlib
from pathlib import Path

import requests
from onnxruntime.quantization import QuantType, quantize_dynamic

REPO = "buildborderless/CommunityForensics-DeepfakeDet-ViT"
REV = "ac6ee457bea904a373065754107451793b56db00"
SRC_SHA = "a42c7d740fbb345ba9a26d469b22f301d73089ce3c6da993877ed2b6965a8ba1"
OUT_SHA = "7a49f4844274687802f158781878717a7c95e4b7f2489e916e4519b1f472c2c6"

out_dir = Path(__file__).resolve().parent.parent / "models_out" / "communityforensics-vits"
out_dir.mkdir(parents=True, exist_ok=True)
fp32 = out_dir / "model.fp32.onnx"
int8 = out_dir / "model.int8.onnx"

if not fp32.exists() or hashlib.sha256(fp32.read_bytes()).hexdigest() != SRC_SHA:
    url = f"https://huggingface.co/{REPO}/resolve/{REV}/onnx/model.onnx"
    print(f"downloading {url}")
    r = requests.get(url, timeout=600)
    r.raise_for_status()
    fp32.write_bytes(r.content)
got = hashlib.sha256(fp32.read_bytes()).hexdigest()
assert got == SRC_SHA, f"upstream sha mismatch: {got}"
print(f"fp32 ok ({fp32.stat().st_size/1e6:.1f} MB)")

quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8,
                 op_types_to_quantize=["MatMul"],
                 extra_options={"MatMulConstBOnly": True})
got8 = hashlib.sha256(int8.read_bytes()).hexdigest()
print(f"int8 ok ({int8.stat().st_size/1e6:.1f} MB) sha256 {got8}")
if got8 != OUT_SHA:
    print("NOTE: differs from the released hash — onnxruntime version affects "
          "quantized bytes; the released file was produced with onnxruntime 1.26.0.")
