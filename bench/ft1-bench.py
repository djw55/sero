"""Score a labeled ai/ real/ tree with the OriginLens/Sieve FT1 pipeline:
shorter side -> 440 (bilinear), center-crop 384, ImageNet norm,
p = sigmoid(logit + 0.88), decision at 0.65.
Usage: python ft1-bench.py <folder>
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

root = Path(sys.argv[1])
CROP = 384
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
BIAS = 0.88

sess = ort.InferenceSession("ft1.onnx", providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name


def prep(path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = 440 / min(w, h)
    img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    w, h = img.size
    l, t = (w - CROP) // 2, (h - CROP) // 2
    img = img.crop((l, t, l + CROP, t + CROP))
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


results = []
for label in ("ai", "real"):
    for f in sorted((root / label).iterdir()):
        if f.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            continue
        try:
            logit_val = float(sess.run(None, {inp: prep(f)})[0].reshape(-1)[0])
            p = 1 / (1 + math.exp(-(logit_val + BIAS)))
        except Exception as ex:
            results.append({"label": label, "file": f.name, "prob": None, "error": str(ex)})
            continue
        results.append({"label": label, "file": f.name, "prob": p})
        if len(results) % 50 == 0:
            print(f"  {len(results)}...", flush=True)

TH = 0.65
ok = [r for r in results if r["prob"] is not None]
ai = [r for r in ok if r["label"] == "ai"]
real = [r for r in ok if r["label"] == "real"]
ai_rec = sum(r["prob"] >= TH for r in ai) / len(ai)
real_rec = sum(r["prob"] < TH for r in real) / len(real)
print(f"\nFT1 @ 0.65: n={len(ok)} errors={len(results)-len(ok)}")
print(f"AI recall:   {ai_rec*100:.1f}% ({len(ai)})")
print(f"Real recall: {real_rec*100:.1f}% ({len(real)})")
print(f"Balanced accuracy: {(ai_rec+real_rec)/2*100:.1f}%")
(root / "ft1-results.json").write_text(json.dumps(results, indent=1))
