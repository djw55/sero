"""Run LocalLens's shipped detector.onnx over an ai/ real/ folder tree.
ViT-B/16: 224x224, rescale 1/255, mean/std 0.5, softmax([real, ai]), p(ai)>=0.5.
Usage: python locallens-bench.py <folder>
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

root = Path(sys.argv[1])
sess = ort.InferenceSession("locallens/model/detector.onnx", providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name

def prob_ai(path):
    img = Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x = x.transpose(2, 0, 1)[None]
    logits = sess.run(None, {inp: x})[0][0]
    e = np.exp(logits - logits.max())
    return float(e[1] / e.sum())

results = []
for label in ("ai", "real"):
    for f in sorted((root / label).iterdir()):
        if f.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            continue
        try:
            p = prob_ai(f)
        except Exception as ex:
            results.append({"label": label, "file": f.name, "prob": None, "error": str(ex)})
            continue
        results.append({"label": label, "file": f.name, "prob": p})
        if len(results) % 50 == 0:
            print(f"  {len(results)}...", flush=True)

ok = [r for r in results if r["prob"] is not None]
ai = [r for r in ok if r["label"] == "ai"]
real = [r for r in ok if r["label"] == "real"]
ai_rec = sum(r["prob"] >= 0.5 for r in ai) / len(ai)
real_rec = sum(r["prob"] < 0.5 for r in real) / len(real)
print(f"\nLocalLens @ raw 0.5 (= UI 65%): n={len(ok)} errors={len(results)-len(ok)}")
print(f"AI recall:   {ai_rec*100:.1f}% ({len(ai)})")
print(f"Real recall: {real_rec*100:.1f}% ({len(real)})")
print(f"Balanced accuracy: {(ai_rec+real_rec)/2*100:.1f}%")
(root / "locallens-results.json").write_text(json.dumps(results, indent=1))
