"""Evaluate exported ONNX detectors on the local benchmark with web-realistic degradations.

1. Precompute degraded copies (deterministic per file): none / downsize+jpeg / heavier jpeg / webp.
2. For each model in models_out/, run the int8 ONNX with its own preprocessing spec.
3. Write bench/preds_<model>.csv (path,label,source,generator,degradation,prob).

Usage: python bench/eval.py [model_key ...]
"""
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

BENCH = Path(__file__).resolve().parent
DATA = BENCH / "data"
DEG = BENCH / "degraded"
MODELS = BENCH.parent / "models_out"

Image.MAX_IMAGE_PIXELS = None

DEGRADATIONS = ["none", "web512_q75", "web384_q60", "q85", "webp512_q70"]


def pick_degradation(relpath: str) -> str:
    h = int(hashlib.md5(relpath.encode()).hexdigest(), 16)
    return DEGRADATIONS[h % len(DEGRADATIONS)]


def degrade(img: Image.Image, kind: str) -> Image.Image:
    img = img.convert("RGB")
    if kind == "none":
        return img

    def down(im, mx):
        w, h = im.size
        s = min(1.0, mx / max(w, h))
        if s < 1.0:
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
        return im

    if kind == "web512_q75":
        img = down(img, 512)
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=75)
    elif kind == "web384_q60":
        img = down(img, 384)
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=60)
    elif kind == "q85":
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=85)
    elif kind == "webp512_q70":
        img = down(img, 512)
        buf = io.BytesIO(); img.save(buf, "WEBP", quality=70)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def precompute():
    rows = list(csv.DictReader(open(DATA / "labels.csv")))
    out_rows = []
    DEG.mkdir(exist_ok=True)
    for r in rows:
        rel = r["path"]
        kind = pick_degradation(rel)
        dst = DEG / (rel.replace("\\", "__").replace("/", "__") + ".png")
        if not dst.exists():
            try:
                img = Image.open(DATA / rel)
                img = degrade(img, kind)
                img.save(dst, "PNG")
            except Exception as e:
                print(f"skip {rel}: {e}")
                continue
        out_rows.append({**r, "degradation": kind, "file": str(dst)})
    with open(BENCH / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader(); w.writerows(out_rows)
    print(f"precomputed {len(out_rows)} degraded images")
    return out_rows


def load_manifest():
    p = BENCH / "manifest.csv"
    if p.exists():
        return list(csv.DictReader(open(p)))
    return precompute()


def preprocess(img: Image.Image, spec) -> np.ndarray:
    W, H = spec["width"], spec["height"]
    resample = {0: Image.NEAREST, 2: Image.BILINEAR, 3: Image.BICUBIC}.get(spec.get("resample", 2), Image.BILINEAR)
    if spec.get("resizeMode") == "shortest_edge_center_crop":
        w, h = img.size
        se = spec.get("shortestEdge") or max(W, H)
        s = se / min(w, h)
        img = img.resize((max(W, round(w * s)), max(H, round(h * s))), resample)
        w, h = img.size
        left, top = (w - W) // 2, (h - H) // 2
        img = img.crop((left, top, left + W, top + H))
    else:
        img = img.resize((W, H), resample)
    x = np.asarray(img, dtype=np.float32) * spec.get("rescale", 1 / 255)
    mean = np.array(spec["mean"], dtype=np.float32)
    std = np.array(spec["std"], dtype=np.float32)
    x = (x - mean) / std
    return x.transpose(2, 0, 1)


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def run_model(key: str, manifest, variant="int8"):
    mdir = MODELS / key
    spec = json.loads((mdir / "config.json").read_text())
    model_file = mdir / ("model.int8.onnx" if variant == "int8" else "model.onnx")
    sess = ort.InferenceSession(str(model_file), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    suffix = "" if variant == "int8" else f"-{variant}"
    out_path = BENCH / f"preds_{key}{suffix}.csv"
    done = set()
    if out_path.exists():
        done = {r["file"] for r in csv.DictReader(open(out_path))}
    mode = "a" if done else "w"
    f = open(out_path, mode, newline="")
    w = csv.writer(f)
    if not done:
        w.writerow(["file", "path", "label", "source", "generator", "degradation", "prob"])

    BS = 8
    batch, metas = [], []

    def flush():
        nonlocal batch, metas
        if not batch:
            return
        x = np.stack(batch)
        logits = sess.run(None, {input_name: x})[0]
        probs = softmax(logits)
        for meta, p in zip(metas, probs):
            if "aiIndex" in spec:
                pai = float(p[spec["aiIndex"]])
            else:
                pai = float(1.0 - p[spec["realIndex"]])
            w.writerow([meta["file"], meta["path"], meta["label"], meta["source"],
                        meta["generator"], meta["degradation"], f"{pai:.6f}"])
        batch, metas = [], []

    n = 0
    for r in manifest:
        if r["file"] in done:
            continue
        try:
            img = Image.open(r["file"]).convert("RGB")
        except Exception:
            continue
        batch.append(preprocess(img, spec))
        metas.append(r)
        if len(batch) >= BS:
            flush()
        n += 1
        if n % 400 == 0:
            print(f"  {key}: {n}", flush=True)
            f.flush()
    flush()
    f.close()
    print(f"{key}: wrote {out_path}")


if __name__ == "__main__":
    manifest = load_manifest()
    args = sys.argv[1:]
    variant = "int8"
    if args and args[0] == "--variant":
        variant = args[1]
        args = args[2:]
    keys = args or ["ateeqq-siglip2", "organika-swin", "nyuad-vit", "haywoodsloan-swinv2"]
    for k in keys:
        run_model(k, manifest, variant)
