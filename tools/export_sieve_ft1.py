"""Reproduce the sieve-ft1-vits384 int8 ONNX from the pinned upstream release.

The upstream artifact ships float16 weights, which onnxruntime-web's WASM
execution provider cannot run; this converts the graph to float32 and then
applies MatMul-only int8 dynamic quantization (ConvInteger is likewise
unsupported by the WASM EP).

Usage: python tools/export_sieve_ft1.py
Requires: pip install onnx onnxruntime requests
"""
import hashlib
from pathlib import Path

import numpy as np
import onnx
import requests
from onnx import TensorProto, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic

URL = ("https://github.com/Phineas1500/sieve-ai-image-detector/releases/"
       "download/v0.1.0/ft1_best_fp16.onnx")
SRC_SHA = "87277637277f7d4f82222f0aaf1b4b114132ca13e5e4f02f71a65693e9606aed"
OUT_SHA = "0d6e0c52e1187aa68f54ce7e185c4bf4c5bb214889f937628ab9d0a4e9fc96b0"

out_dir = Path(__file__).resolve().parent.parent / "models_out" / "sieve-ft1-vits384"
out_dir.mkdir(parents=True, exist_ok=True)
fp16 = out_dir / "ft1_best_fp16.onnx"
fp32 = out_dir / "model.fp32.onnx"
int8 = out_dir / "model.int8.onnx"

if not fp16.exists() or hashlib.sha256(fp16.read_bytes()).hexdigest() != SRC_SHA:
    print(f"downloading {URL}")
    r = requests.get(URL, timeout=900)
    r.raise_for_status()
    fp16.write_bytes(r.content)
got = hashlib.sha256(fp16.read_bytes()).hexdigest()
assert got == SRC_SHA, f"upstream sha mismatch: {got}"
print(f"fp16 ok ({fp16.stat().st_size/1e6:.1f} MB)")

m = onnx.load(str(fp16))
for init in m.graph.initializer:
    if init.data_type == TensorProto.FLOAT16:
        arr = numpy_helper.to_array(init).astype(np.float32)
        init.CopyFrom(numpy_helper.from_array(arr, init.name))
for node in m.graph.node:
    if node.op_type == "Constant":
        for attr in node.attribute:
            if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT16:
                arr = numpy_helper.to_array(attr.t).astype(np.float32)
                attr.t.CopyFrom(numpy_helper.from_array(arr, attr.t.name))
    elif node.op_type == "Cast":
        for attr in node.attribute:
            if attr.name == "to" and attr.i == TensorProto.FLOAT16:
                attr.i = TensorProto.FLOAT
for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
    if vi.type.tensor_type.elem_type == TensorProto.FLOAT16:
        vi.type.tensor_type.elem_type = TensorProto.FLOAT
onnx.checker.check_model(m)
onnx.save(m, str(fp32))
print(f"fp32 ok ({fp32.stat().st_size/1e6:.1f} MB)")

quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8,
                 op_types_to_quantize=["MatMul"],
                 extra_options={"MatMulConstBOnly": True})
got8 = hashlib.sha256(int8.read_bytes()).hexdigest()
print(f"int8 ok ({int8.stat().st_size/1e6:.1f} MB) sha256 {got8}")
if got8 != OUT_SHA:
    print("NOTE: differs from the released hash — onnxruntime version affects "
          "quantized bytes; the released file was produced with onnxruntime 1.26.0.")
