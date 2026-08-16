"""Build web-delivery variants of a labeled ai/ real/ folder tree.
Each condition mimics a real publishing pipeline: CMS resize + re-encode.
Usage: python degrade.py <src-folder> <condition>
Conditions: jpeg60 | web512 | webp80 | small384
"""
import io
import sys
from pathlib import Path

from PIL import Image

src = Path(sys.argv[1])
cond = sys.argv[2]
dst = Path(f"{src}-{cond}")


def down(im, mx):
    w, h = im.size
    s = min(1.0, mx / max(w, h))
    if s < 1.0:
        im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
    return im


def apply(im):
    im = im.convert("RGB")
    buf = io.BytesIO()
    if cond == "jpeg60":
        im.save(buf, "JPEG", quality=60)
        return buf, "jpg"
    if cond == "web512":
        down(im, 512).save(buf, "JPEG", quality=40)
        return buf, "jpg"
    if cond == "webp80":
        down(im, 1024).save(buf, "WEBP", quality=80)
        return buf, "webp"
    if cond == "small384":
        down(im, 384).save(buf, "JPEG", quality=70)
        return buf, "jpg"
    raise SystemExit(f"unknown condition {cond}")


n = 0
for label in ("ai", "real"):
    out = dst / label
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted((src / label).iterdir()):
        if f.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            continue
        buf, ext = apply(Image.open(f))
        (out / f"{f.stem}.{ext}").write_bytes(buf.getvalue())
        n += 1
print(f"{dst}: {n} images")
