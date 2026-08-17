"""Leave-one-slice-out validation of subset choice.
For each slice: fit the stacker on the OTHER slices, score the held-out one.
Reports honest generalization to an unseen delivery condition/domain.
"""
import itertools
import json
import math
from pathlib import Path

import numpy as np

MEMBERS = ["ateeqq-siglip2", "xrayon-convnextv2", "communityforensics-vits", "sieve-ft1-vits384"]
SHORT = {"ateeqq-siglip2": "siglip", "xrayon-convnextv2": "convnext",
         "communityforensics-vits": "cf", "sieve-ft1-vits384": "ft1"}
T = math.log(0.65 / 0.35)


def logit(p):
    p = min(max(float(p), 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))


def load(path):
    X, y = [], []
    for r in json.load(open(path)):
        # raw scores only — see fit-stack.py: fitting on calibrated scores and
        # installing the result drops the capture-time calibration layer
        pm = r.get("perModelRaw")
        if pm is None and r.get("perModel") is not None:
            raise SystemExit(
                f"{path}: captures carry perModel but not perModelRaw — "
                "re-capture with a current build; fits must use raw scores"
            )
        pm = pm or {}
        if r.get("prob") is None or any(m not in pm for m in MEMBERS):
            continue
        X.append([logit(pm[m]) for m in MEMBERS])
        y.append(1 if r["label"] == "ai" else 0)
    return np.array(X, dtype=float), np.array(y, dtype=float)


slices = {}
for f in sorted(Path(".").glob("cal*/passive4*.json")):
    X, y = load(f)
    if len(y):
        slices[f.parent.name] = (X, y)


def balanced(X, y, c, d, idx):
    pred = (X[:, idx] @ c + d >= T).astype(float)
    return (pred[y == 1].mean() + (1 - pred[y == 0]).mean()) / 2


def fit(names, idx, iters=4000, lr=0.08):
    Xs = np.vstack([slices[n][0][:, idx] for n in names])
    ys = np.concatenate([slices[n][1] for n in names])
    w = np.zeros(len(idx))
    b = 0.0
    sw = np.where(ys == 1, 0.5 / ys.mean(), 0.5 / (1 - ys.mean()))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Xs @ w + b)))
        g = (p - ys) * sw
        w -= lr * (Xs.T @ g) / len(ys)
        b -= lr * g.mean()
    # offset chosen to maximise the worst fitted slice
    best = (None, b)
    for dd in np.arange(b - 3.0, b + 3.0, 0.05):
        worst = min(balanced(*slices[n], w, dd, idx) for n in names)
        if best[0] is None or worst > best[0]:
            best = (worst, dd)
    return w, best[1]


rows = []
for k in range(2, len(MEMBERS) + 1):
    for idx in itertools.combinations(range(len(MEMBERS)), k):
        idx = list(idx)
        held = {}
        for out in slices:
            names = [n for n in slices if n != out]
            c, d = fit(names, idx)
            held[out] = balanced(*slices[out], c, d, idx)
        rows.append((min(held.values()), sum(held.values()) / len(held), idx, held))

rows.sort(key=lambda r: (-r[0], -r[1]))
print("leave-one-slice-out (worst held-out, mean held-out):")
for worst, mean, idx, held in rows:
    names = "+".join(SHORT[MEMBERS[i]] for i in idx)
    print(f"  {names:32s} worst {worst*100:5.1f}  mean {mean*100:5.1f}")

worst, mean, idx, held = rows[0]
print(f"\nbest by LOCO: {[SHORT[MEMBERS[i]] for i in idx]}")
print("held-out per slice:", {k: round(v * 100, 1) for k, v in held.items()})
