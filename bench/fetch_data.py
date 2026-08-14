"""Fetch a diverse local benchmark: real + AI images from public datasets.

Sources:
- ComplexDataLab/OpenFakeTiny core/test   (~1.3K, real + ~80 modern generators)
- ComplexDataLab/OpenFakeTiny reddit/test (~1.3K, in-the-wild web images)
- playgroundai/MJHQ-30K                   (Midjourney, first N)
- frgfm/imagenette 320px val              (real photos, first N)
- poloclub/diffusiondb part-000001.zip    (SD 1.x user images)

Writes bench/data/<source>/<n>.<ext> and bench/data/labels.csv
"""
import csv
import io
import sys
import zipfile
from itertools import islice
from pathlib import Path

import requests
from datasets import load_dataset, Image as DsImage

ROOT = Path(__file__).resolve().parent / "data"
ROOT.mkdir(parents=True, exist_ok=True)
rows = []


def save_stream(name, ds, n, label_fn, gen_fn, img_col="image"):
    outdir = ROOT / name
    outdir.mkdir(exist_ok=True)
    ds = ds.cast_column(img_col, DsImage(decode=False))
    count = 0
    for i, ex in enumerate(islice(ds, n)):
        raw = ex[img_col]
        data = raw.get("bytes")
        if data is None:
            continue
        ext = "png" if data[:2] == b"\x89P" else ("webp" if data[8:12] == b"WEBP" else "jpg")
        p = outdir / f"{i:05d}.{ext}"
        p.write_bytes(data)
        rows.append([str(p.relative_to(ROOT)), label_fn(ex), name, gen_fn(ex)])
        count += 1
        if count % 200 == 0:
            print(f"  {name}: {count}", flush=True)
    print(f"{name}: saved {count}")


def openfake(config, name, n):
    ds = load_dataset("ComplexDataLab/OpenFakeTiny", config, split="test", streaming=True)
    save_stream(
        name, ds, n,
        label_fn=lambda ex: "real" if str(ex.get("label", "")).lower() == "real" else "ai",
        gen_fn=lambda ex: str(ex.get("model", "")),
    )


def mjhq(n):
    ds = load_dataset("playgroundai/MJHQ-30K", split="test", streaming=True)
    save_stream("mjhq", ds, n, label_fn=lambda ex: "ai", gen_fn=lambda ex: "midjourney")


def imagenette(n):
    ds = load_dataset("frgfm/imagenette", "320px", split="validation", streaming=True)
    save_stream("imagenette", ds, n, label_fn=lambda ex: "real", gen_fn=lambda ex: "camera")


def diffusiondb(n):
    url = "https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main/images/part-000001.zip"
    outdir = ROOT / "diffusiondb"
    outdir.mkdir(exist_ok=True)
    print("downloading diffusiondb zip…", flush=True)
    r = requests.get(url, timeout=600)
    r.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    count = 0
    for info in zf.infolist():
        if not info.filename.lower().endswith((".png", ".jpg", ".webp")):
            continue
        data = zf.read(info)
        p = outdir / f"{count:05d}{Path(info.filename).suffix.lower()}"
        p.write_bytes(data)
        rows.append([str(p.relative_to(ROOT)), "ai", "diffusiondb", "sd-1.x"])
        count += 1
        if count >= n:
            break
    print(f"diffusiondb: saved {count}")


if __name__ == "__main__":
    openfake("core", "openfake_core", 1400)
    openfake("reddit", "openfake_reddit", 1400)
    mjhq(700)
    imagenette(700)
    diffusiondb(600)
    with open(ROOT / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "source", "generator"])
        w.writerows(rows)
    n_ai = sum(1 for r in rows if r[1] == "ai")
    print(f"total {len(rows)} images: {n_ai} ai / {len(rows) - n_ai} real")
