# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Scores, with 95% intervals from resampling patients."""
import numpy as np


def _weighted_auc(y, w, group_end):
    pos, neg = np.cumsum(w * y), np.cumsum(w * (1 - y))
    pos, neg = pos[group_end], neg[group_end]
    dp, dn = np.diff(pos, prepend=0), np.diff(neg, prepend=0)
    if pos[-1] == 0 or neg[-1] == 0:
        return np.nan
    return float((dp * (neg - dn / 2)).sum() / (pos[-1] * neg[-1]))


class Auc:
    """AUROC of one score list, reusable over many patient resamples."""

    def __init__(self, y, score):
        self.order = np.argsort(score, kind="stable")
        s = np.asarray(score)[self.order]
        self.end = np.flatnonzero(np.append(np.diff(s) != 0, True))
        self.y = np.asarray(y, float)[self.order]

    def __call__(self, w=None):
        w = np.ones(len(self.y)) if w is None else w[self.order]
        return _weighted_auc(self.y, w, self.end)


def auroc(y, score):
    return Auc(y, score)()


def patient_weights(patients, times=500, seed=7):
    """How often each image counts in each resample of patients."""
    _, code = np.unique(patients, return_inverse=True)
    n = code.max() + 1
    rng = np.random.default_rng(seed)
    for _ in range(times):
        yield np.bincount(rng.integers(0, n, n), minlength=n)[code].astype(float)


def compare(y, scores, patients, pairs=(), times=500):
    """AUROC with interval per method, and the difference with interval for each (first, second) pair."""
    aucs = {k: Auc(y, s) for k, s in scores.items()}
    draws = {k: [] for k in scores}
    for w in patient_weights(patients, times):
        for k, a in aucs.items():
            draws[k].append(a(w))
    out = {}
    for k in scores:
        lo, hi = np.nanpercentile(draws[k], [2.5, 97.5])
        out[k] = {"auroc": aucs[k](), "low": float(lo), "high": float(hi)}
    for a, b in pairs:
        d = np.array(draws[a]) - np.array(draws[b])
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        out[f"{a} minus {b}"] = {"difference": aucs[a]() - aucs[b](), "low": float(lo), "high": float(hi)}
    return out


def full(y, score, rate):
    """All reported measures. The cut-off marks the top `rate` share as positive, the same rule for every method."""
    y, score = np.asarray(y).astype(bool), np.asarray(score, float)
    order = np.argsort(-score, kind="stable")
    hits = np.cumsum(y[order])
    precision = hits / np.arange(1, len(y) + 1)
    called = np.zeros(len(y), bool)
    called[order[:max(1, int(round(rate * len(y))))]] = True
    tp, fp = (called & y).sum(), (called & ~y).sum()
    recall, prec = tp / y.sum(), tp / max(1, called.sum())
    spec = 1 - fp / (~y).sum()
    cut = np.quantile(score[~y], 0.9)
    return {
        "auroc": auroc(y, score), "auprc": float((precision * y[order]).sum() / y.sum()),
        "recall": float(recall), "precision": float(prec), "f1": float(2 * tp / (called.sum() + y.sum())),
        "accuracy": float((called == y).mean()), "balanced_accuracy": float((recall + spec) / 2),
        "recall_at_90_specificity": float((score[y] > cut).mean()), "positives": int(y.sum()), "n": int(len(y)),
    }
