"""Analyze predictions: pick best model/ensemble, fit calibration so the
optimal operating point lands at the required 0.65 confidence threshold.

Split: calibration/eval 50/50 by md5(path) so both halves contain all sources.
Reports balanced accuracy (positive class = ai) on the eval half at 0.65
using calibrated probabilities; prints per-source/per-degradation breakdowns.
"""
import csv
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parent
MODELS = sorted(p.stem[len("preds_"):] for p in BENCH.glob("preds_*.csv"))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def load():
    data = {}
    meta = {}
    for m in MODELS:
        f = BENCH / f"preds_{m}.csv"
        if not f.exists():
            continue
        for r in csv.DictReader(open(f)):
            key = r["path"]
            meta[key] = r
            data.setdefault(key, {})[m] = float(r["prob"])
    avail = [m for m in MODELS if (BENCH / f"preds_{m}.csv").exists()]
    keys = [k for k, v in data.items() if len(v) == len(avail)]
    return keys, data, meta, avail


def balanced_acc(y, p, thr):
    y = np.asarray(y)
    pred = np.asarray(p) >= thr
    tpr = pred[y == 1].mean() if (y == 1).any() else 0
    tnr = (~pred[y == 0]).mean() if (y == 0).any() else 0
    return (tpr + tnr) / 2, tpr, tnr


def auc(y, p):
    y = np.asarray(y); p = np.asarray(p)
    order = np.argsort(p)
    ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
    n1 = (y == 1).sum(); n0 = (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def best_threshold(y, p):
    cands = np.unique(np.round(p, 4))
    best, bt = -1, 0.5
    for t in cands:
        ba, _, _ = balanced_acc(y, p, t)
        if ba > best:
            best, bt = ba, t
    return bt, best


def evaluate(name, probs, y, calib_mask):
    """probs: raw ensemble probs; fit b (and a grid) on calib half, eval on other."""
    z = logit(probs)
    yc, ye = y[calib_mask], y[~calib_mask]
    zc, ze = z[calib_mask], z[~calib_mask]

    best = None
    for a in [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0]:
        t_opt, _ = best_threshold(yc, sigmoid(a * zc))
        b = logit(np.array([0.65]))[0] - a * logit(np.array([t_opt]))[0]
        pc = sigmoid(a * zc + b)
        ba_c, _, _ = balanced_acc(yc, pc, 0.65)
        if best is None or ba_c > best[0]:
            best = (ba_c, a, b)
    _, a, b = best
    pe = sigmoid(a * ze + b)
    ba, tpr, tnr = balanced_acc(ye, pe, 0.65)
    return {"name": name, "a": round(a, 3), "b": round(float(b), 3),
            "eval_ba@0.65": round(float(ba), 4), "tpr": round(float(tpr), 4),
            "tnr": round(float(tnr), 4), "auc": round(float(auc(ye, pe)), 4)}


def main():
    keys, data, meta, avail = load()
    print(f"joined {len(keys)} images across {avail}")
    y = np.array([1 if meta[k]["label"] == "ai" else 0 for k in keys])
    calib_mask = np.array([int(hashlib.md5(k.encode()).hexdigest(), 16) % 2 == 0 for k in keys])

    P = {m: np.array([data[k][m] for k in keys]) for m in avail}

    results = []
    # singles
    for m in avail:
        results.append(evaluate(m, P[m], y, calib_mask))
    # pairs and triples (mean logit)
    for r in (2, 3):
        for combo in itertools.combinations(avail, r):
            z = np.mean([logit(P[m]) for m in combo], axis=0)
            results.append(evaluate("+".join(combo), sigmoid(z), y, calib_mask))

    results.sort(key=lambda x: -x["eval_ba@0.65"])
    print(f"\n{'model':55s} {'BA@65':>7s} {'TPR':>7s} {'TNR':>7s} {'AUC':>7s}  a, b")
    for r in results:
        print(f"{r['name']:55s} {r['eval_ba@0.65']:7.4f} {r['tpr']:7.4f} {r['tnr']:7.4f} {r['auc']:7.4f}  {r['a']}, {r['b']}")

    # breakdown for the winner
    win = results[0]["name"].split("+")
    z = np.mean([logit(P[m]) for m in win], axis=0)
    a, b = results[0]["a"], results[0]["b"]
    p = sigmoid(a * z + b)
    print(f"\nwinner: {results[0]['name']}  (calib a={a}, b={b})")

    print("\nper-source accuracy at 0.65 (eval half):")
    em = ~calib_mask
    for src in sorted({meta[k]["source"] for k in keys}):
        idx = np.array([meta[k]["source"] == src for k in keys]) & em
        if idx.sum() == 0:
            continue
        yy, pp = y[idx], p[idx]
        acc = ((pp >= 0.65) == (yy == 1)).mean()
        print(f"  {src:20s} n={idx.sum():5d} acc={acc:.4f}")

    print("\nper-degradation balanced accuracy (eval half):")
    for deg in sorted({meta[k]["degradation"] for k in keys}):
        idx = np.array([meta[k]["degradation"] == deg for k in keys]) & em
        if idx.sum() == 0:
            continue
        ba, tpr, tnr = balanced_acc(y[idx], p[idx], 0.65)
        print(f"  {deg:15s} n={idx.sum():5d} BA={ba:.4f} (tpr {tpr:.3f} / tnr {tnr:.3f})")

    print("\nweakest generators (eval half, flagged rate):")
    gens = {}
    for i, k in enumerate(keys):
        if not em[i] or y[i] != 1:
            continue
        g = meta[k]["generator"] or "?"
        gens.setdefault(g, []).append(p[i] >= 0.65)
    rows = [(g, np.mean(v), len(v)) for g, v in gens.items() if len(v) >= 10]
    rows.sort(key=lambda x: x[1])
    for g, r, n in rows[:15]:
        print(f"  {g:40s} n={n:4d} detected={r:.3f}")

    (BENCH / "analysis.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
