"""Analyze predictions: pick best model/ensemble, fit calibration so the
optimal operating point lands at the required 0.65 confidence threshold.

Split: three-way by md5(path) so all parts contain all sources —
calibration 50% (fits a/b), selection 25% (ranks candidates), holdout 25%
(reports the winner, untouched by fitting or selection). Balanced accuracy
(positive class = ai) at 0.65 on calibrated probabilities; prints
per-source/per-degradation breakdowns on the holdout.

Usage: python bench/analyze.py [model_key ...]   restrict the candidate pool
(default: every preds_*.csv found).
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


def load(pool):
    data = {}
    meta = {}
    for m in pool:
        f = BENCH / f"preds_{m}.csv"
        if not f.exists():
            sys.exit(f"missing predictions: {f} (have {MODELS})")
        for r in csv.DictReader(open(f)):
            key = r["path"]
            meta[key] = r
            data.setdefault(key, {})[m] = float(r["prob"])
    keys = [k for k, v in data.items() if len(v) == len(pool)]
    return keys, data, meta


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


def fit_calibration(probs, y, calib_mask):
    """Fit a/b on the calibration part so the BA-optimal cut maps to 0.65."""
    z = logit(probs)
    yc, zc = y[calib_mask], z[calib_mask]
    best = None
    for a in [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0]:
        t_opt, _ = best_threshold(yc, sigmoid(a * zc))
        b = logit(np.array([0.65]))[0] - a * logit(np.array([t_opt]))[0]
        pc = sigmoid(a * zc + b)
        ba_c, _, _ = balanced_acc(yc, pc, 0.65)
        if best is None or ba_c > best[0]:
            best = (ba_c, a, b)
    _, a, b = best
    return a, float(b)


def evaluate(name, probs, y, calib_mask, part_mask):
    """Fit on the calib part, report metrics on part_mask (select or holdout)."""
    a, b = fit_calibration(probs, y, calib_mask)
    pe = sigmoid(a * logit(probs)[part_mask] + b)
    ye = y[part_mask]
    ba, tpr, tnr = balanced_acc(ye, pe, 0.65)
    return {"name": name, "a": round(a, 3), "b": round(b, 3),
            "ba@0.65": round(float(ba), 4), "tpr": round(float(tpr), 4),
            "tnr": round(float(tnr), 4), "auc": round(float(auc(ye, pe)), 4)}


def main():
    pool = sys.argv[1:] or MODELS
    keys, data, meta = load(pool)
    print(f"joined {len(keys)} images; candidate pool {pool}")
    y = np.array([1 if meta[k]["label"] == "ai" else 0 for k in keys])
    h = np.array([int(hashlib.md5(k.encode()).hexdigest(), 16) % 4 for k in keys])
    calib_mask = (h == 0) | (h == 2)   # 50%: fits calibration
    select_mask = h == 1               # 25%: ranks candidates
    holdout_mask = h == 3              # 25%: untouched, reports the winner
    print(f"split: calib {calib_mask.sum()} / select {select_mask.sum()} / holdout {holdout_mask.sum()}")

    P = {m: np.array([data[k][m] for k in keys]) for m in pool}

    def ens_probs(names):
        return sigmoid(np.mean([logit(P[m]) for m in names], axis=0))

    results = []
    for r in (1, 2, 3):
        for combo in itertools.combinations(pool, r):
            results.append(evaluate("+".join(combo), ens_probs(combo), y, calib_mask, select_mask))

    results.sort(key=lambda x: -x["ba@0.65"])
    print(f"\nranked on SELECT part:\n{'model':55s} {'BA@65':>7s} {'TPR':>7s} {'TNR':>7s} {'AUC':>7s}  a, b")
    for r in results:
        print(f"{r['name']:55s} {r['ba@0.65']:7.4f} {r['tpr']:7.4f} {r['tnr']:7.4f} {r['auc']:7.4f}  {r['a']}, {r['b']}")

    # winner chosen on select; report it on the untouched holdout
    win = results[0]["name"].split("+")
    final = evaluate(results[0]["name"], ens_probs(win), y, calib_mask, holdout_mask)
    print(f"\nwinner (chosen on select): {final['name']}  (calib a={final['a']}, b={final['b']})")
    print(f"HOLDOUT BA@0.65 = {final['ba@0.65']:.4f}  (tpr {final['tpr']:.4f} / tnr {final['tnr']:.4f} / auc {final['auc']:.4f})")

    a, b = final["a"], final["b"]
    p = sigmoid(a * logit(ens_probs(win)) + b)

    print("\nper-source accuracy at 0.65 (holdout):")
    em = holdout_mask
    for src in sorted({meta[k]["source"] for k in keys}):
        idx = np.array([meta[k]["source"] == src for k in keys]) & em
        if idx.sum() == 0:
            continue
        yy, pp = y[idx], p[idx]
        acc = ((pp >= 0.65) == (yy == 1)).mean()
        print(f"  {src:20s} n={idx.sum():5d} acc={acc:.4f}")

    print("\nper-degradation balanced accuracy (holdout):")
    for deg in sorted({meta[k]["degradation"] for k in keys}):
        idx = np.array([meta[k]["degradation"] == deg for k in keys]) & em
        if idx.sum() == 0:
            continue
        ba, tpr, tnr = balanced_acc(y[idx], p[idx], 0.65)
        print(f"  {deg:15s} n={idx.sum():5d} BA={ba:.4f} (tpr {tpr:.3f} / tnr {tnr:.3f})")

    print("\nweakest generators (holdout, flagged rate):")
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

    (BENCH / "analysis.json").write_text(json.dumps({"select_ranking": results, "holdout_winner": final}, indent=2))


if __name__ == "__main__":
    main()
