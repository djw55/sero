"""Score a bombek ONNX variant on a fixed 120-image subset and report AUC.

Usage: python bench/compare_bombek_quant.py <model_filename> [N]
Caches results in bench/bombek_subset_probs.json keyed by filename so variants
can be compared without re-running fp32.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval import preprocess, softmax  # noqa: E402

BENCH = Path(__file__).resolve().parent
MDIR = BENCH.parent / "models_out" / "bombek-siglip-dinov2"
CACHE = BENCH / "bombek_subset_probs.json"
model_file = sys.argv[1] if len(sys.argv) > 1 else "model.onnx"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 120

spec = json.loads((MDIR / "config.json").read_text())
rows = list(csv.DictReader(open(BENCH / "preds_bombek-siglip-dinov2.csv")))
ai = [r for r in rows if r["label"] == "ai"][: N // 2]
real = [r for r in rows if r["label"] == "real"][: N // 2]
subset = ai + real

cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}

if model_file not in cache:
    sess = ort.InferenceSession(str(MDIR / model_file), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    probs = {}
    for i, r in enumerate(subset):
        img = Image.open(r["file"]).convert("RGB")
        x = preprocess(img, spec)[None]
        logits = sess.run(None, {name: x})[0]
        probs[r["file"]] = float(softmax(logits)[0][spec["aiIndex"]])
        if (i + 1) % 20 == 0:
            print(f"{i+1}/{len(subset)}", flush=True)
    cache[model_file] = probs
    CACHE.write_text(json.dumps(cache))

# int8 (original dynamic quant) probs come from the eval csv
cache.setdefault("model.int8.onnx", {r["file"]: float(r["prob"]) for r in subset})

def auc(y, p):
    order = np.argsort(p); ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    n1 = (y == 1).sum(); n0 = (y == 0).sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

y = np.array([1 if r["label"] == "ai" else 0 for r in subset])
ref = cache.get("model.onnx")
for mf, probs in cache.items():
    if any(r["file"] not in probs for r in subset):
        continue
    p = np.array([probs[r["file"]] for r in subset])
    line = f"{mf:22s} AUC={auc(y, p):.4f}  p|ai={p[y==1].mean():.3f} p|real={p[y==0].mean():.3f}"
    if ref and mf != "model.onnx":
        pr = np.array([ref[r["file"]] for r in subset])
        line += f"  corr_vs_fp32={np.corrcoef(p, pr)[0,1]:.4f}"
    print(line)
