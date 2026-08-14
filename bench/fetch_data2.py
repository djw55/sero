"""Finish benchmark assembly: recover OpenFake labels, add real photos + diffusiondb, write labels.csv."""
import csv
import io
import zipfile
from itertools import islice
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent / "data"
rows = []


def rows_api(dataset, config, split, offset, length=100):
    r = requests.get(
        "https://datasets-server.huggingface.co/rows",
        params={"dataset": dataset, "config": config, "split": split,
                "offset": offset, "length": length},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["rows"]


def recover_openfake(config, name):
    d = ROOT / name
    files = sorted(d.glob("*.*"))
    idx = {int(p.stem): p for p in files}
    n = max(idx) + 1
    got, mismatch = 0, 0
    for off in range(0, n, 100):
        for row in rows_api("ComplexDataLab/OpenFakeTiny", config, "test", off):
            i = row["row_idx"]
            if i not in idx:
                continue
            meta = row["row"]
            img = meta.get("image") or {}
            p = idx[i]
            # verify alignment by dimensions
            try:
                with Image.open(p) as im:
                    w, h = im.size
                if img.get("width") and (w, h) != (img["width"], img["height"]):
                    mismatch += 1
                    continue
            except Exception:
                continue
            label = "real" if str(meta.get("label", "")).lower() == "real" else "ai"
            rows.append([str(p.relative_to(ROOT)), label, name, str(meta.get("model", ""))])
            got += 1
    print(f"{name}: recovered {got} labels, {mismatch} dimension mismatches")


def add_mjhq():
    for p in sorted((ROOT / "mjhq").glob("*.*")):
        rows.append([str(p.relative_to(ROOT)), "ai", "mjhq", "midjourney"])
    print("mjhq: ok")


def stream_source(hf_id, config, split, name, label, gen, n):
    from datasets import load_dataset, Image as DsImage
    outdir = ROOT / name
    outdir.mkdir(exist_ok=True)
    ds = load_dataset(hf_id, config, split=split, streaming=True) if config else \
         load_dataset(hf_id, split=split, streaming=True)
    img_col = "image"
    ds = ds.cast_column(img_col, DsImage(decode=False))
    count = 0
    for i, ex in enumerate(islice(ds, n)):
        raw = ex[img_col]
        data = raw.get("bytes")
        if data is None:
            continue
        ext = "png" if data[:2] == b"\x89P" else "jpg"
        p = outdir / f"{i:05d}.{ext}"
        p.write_bytes(data)
        rows.append([str(p.relative_to(ROOT)), label, name, gen])
        count += 1
    print(f"{name}: saved {count}")


def diffusiondb(n):
    url = "https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main/images/part-000001.zip"
    outdir = ROOT / "diffusiondb"
    outdir.mkdir(exist_ok=True)
    r = requests.get(url, timeout=900)
    r.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    count = 0
    for info in zf.infolist():
        if not info.filename.lower().endswith((".png", ".jpg", ".webp")):
            continue
        p = outdir / f"{count:05d}{Path(info.filename).suffix.lower()}"
        p.write_bytes(zf.read(info))
        rows.append([str(p.relative_to(ROOT)), "ai", "diffusiondb", "sd-1.x"])
        count += 1
        if count >= n:
            break
    print(f"diffusiondb: saved {count}")


if __name__ == "__main__":
    recover_openfake("core", "openfake_core")
    recover_openfake("reddit", "openfake_reddit")
    add_mjhq()
    for args in [
        ("ethz/food101", None, "validation", "food101", "real", "camera", 500),
        ("detection-datasets/coco", None, "val", "coco", "real", "camera", 500),
    ]:
        try:
            stream_source(*args)
        except Exception as e:
            print(f"{args[3]} failed: {e}")
    try:
        diffusiondb(600)
    except Exception as e:
        print(f"diffusiondb failed: {e}")
    with open(ROOT / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "source", "generator"])
        w.writerows(rows)
    n_ai = sum(1 for r in rows if r[1] == "ai")
    print(f"total {len(rows)}: {n_ai} ai / {len(rows) - n_ai} real")
