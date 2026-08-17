"""Choose the ensemble subset and fusion coefficients.

Reads per-model scores captured through the extension across several
(domain x delivery-condition) slices, fits a linear stacker on member logits,
and picks the (subset, offset) maximizing the WORST slice's balanced accuracy
at the fixed 0.65 threshold. Prints manifest-ready values.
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
    rows = json.load(open(path))
    X, y = [], []
    for r in rows:
        # RAW scores only: fitting against perModel (calibrated) scores and
        # installing the result silently drops the calibration that was in
        # effect at capture time — the exact bug this repo shipped once.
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
    name = f.parent.name
    X, y = load(f)
    if len(y):
        slices[name] = (X, y)
        print(f"{name}: n={len(y)} ai={int(y.sum())}")
if not slices:
    raise SystemExit("no captures found")


def balanced(X, y, c, d, idx):
    s = X[:, idx] @ c + d
    pred = (s >= T).astype(float)
    ai = y == 1
    re = y == 0
    return (pred[ai].mean() + (1 - pred[re]).mean()) / 2


def fit_lr(idx, iters=4000, lr=0.08):
    """balanced-class logistic regression pooled over all slices"""
    Xs = np.vstack([X[:, idx] for X, _ in slices.values()])
    ys = np.concatenate([y for _, y in slices.values()])
    w = np.zeros(len(idx))
    b = 0.0
    wpos = 0.5 / max(ys.mean(), 1e-9)
    wneg = 0.5 / max(1 - ys.mean(), 1e-9)
    sw = np.where(ys == 1, wpos, wneg)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Xs @ w + b)))
        g = (p - ys) * sw
        w -= lr * (Xs.T @ g) / len(ys)
        b -= lr * g.mean()
    return w, b


results = []
for k in range(1, len(MEMBERS) + 1):
    for idx in itertools.combinations(range(len(MEMBERS)), k):
        idx = list(idx)
        c, d0 = fit_lr(idx)
        best = None
        for dd in np.arange(d0 - 3.0, d0 + 3.0, 0.05):
            scores = {n: balanced(X, y, c, dd, idx) for n, (X, y) in slices.items()}
            worst = min(scores.values())
            mean = sum(scores.values()) / len(scores)
            if best is None or (worst, mean) > (best[0], best[1]):
                best = (worst, mean, dd, scores)
        worst, mean, dd, scores = best
        results.append((worst, mean, idx, c, dd, scores))

results.sort(key=lambda r: (-r[0], -r[1]))
print("\nsubset ranking (worst slice, mean):")
for worst, mean, idx, c, dd, scores in results[:8]:
    names = "+".join(SHORT[MEMBERS[i]] for i in idx)
    print(f"  {names:34s} worst {worst*100:5.1f}  mean {mean*100:5.1f}")

worst, mean, idx, c, dd, scores = results[0]
print(f"\nbest subset: {[MEMBERS[i] for i in idx]}")
print("per-slice:", {k: round(v * 100, 1) for k, v in scores.items()})
n = len(idx)
print("\nmanifest values (weight=1 for each member; a_i scales the member logit):")
print(f'  top-level "fusionBias": {dd*n:.4f}   # stacker intercept, kept out of any')
print("                                       # member so a failed model cannot drop it")
for j, i in enumerate(idx):
    print(f"  {MEMBERS[i]}: weight 1, calib a={c[j]*n:.4f}, b=0.0")
print("\nmembers to disable:", [MEMBERS[i] for i in range(len(MEMBERS)) if i not in idx])
