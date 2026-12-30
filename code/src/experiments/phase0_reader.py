# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Phase 0, second half: practice hints on public findings.

Half of the public patients act as sender, the other half as receiver. The practised finding is always
one that the descriptor network in use has not seen. Results are scored leaving that finding out.
"""
import json
import pickle

import numpy as np

from experiments import settings as cfg
from experiments.data import holdout, load_table, split
from experiments.metrics import auroc
from experiments.phase0_networks import FOLDS
from salsa.describe import DESCRIPTORS
from salsa.hint import View, build, measure_confidence
from salsa.manifest import BASE_CHANNELS, BASE_SCALARS
from salsa.reader import SCORES, Reader, match, reader_inputs


def fields(rows, evidence, seen):
    """Joins the base fields with the located values of the learned descriptors."""
    names = [DESCRIPTORS[f] for f in seen]
    base = np.load(cfg.CACHE / "base_scalars.npy", mmap_mode="r")[rows]
    cells = np.load(cfg.CACHE / "base_cells.npy", mmap_mode="r")[rows]
    peak = evidence.reshape(len(rows), len(seen), -1).astype(np.float32).max(-1)
    return (np.concatenate([base, peak], 1), np.concatenate([cells, evidence], 1),
            BASE_SCALARS + [f"peak_{n}" for n in names], BASE_CHANNELS + names)


def practice_views(table, public, ridge):
    """One (sender view, receiver view) pair per fold and direction."""
    a, b = holdout(table, public, 0.5, 11)
    where = {r: k for k, r in enumerate(public)}
    for k, hidden in enumerate(FOLDS):
        seen = [f for f in cfg.PUBLIC_FINDINGS if f not in hidden]
        evidence = np.load(cfg.CACHE / f"evidence_fold{k}.npy", mmap_mode="r")
        views = {}
        for name, r in (("a", a), ("b", b)):
            views[name] = View.of(*fields(r, evidence[[where[i] for i in r]], seen), ridge=ridge)
        for s, r, sr, rr in (("a", "b", a, b), ("b", "a", b, a)):
            yield k, hidden, views[s], views[r], sr, rr


def practice_tasks(table, public, ridge, use=None, change=None):
    """Every public finding in both directions: reader inputs, true labels and the hint behind them.

    use limits the hint elements read. change edits each hint before it is read (for ablations).
    """
    tasks = []
    for _, hidden, sender, receiver, sr, rr in practice_views(table, public, ridge):
        for finding in hidden:
            y = table[finding].to_numpy()
            c, parts = measure_confidence(sender, y[sr], finding, "public-a")
            hint = build(sender, y[sr], finding, "public-a", label=finding, confidence=c)
            hint = change(hint) if change else hint
            scores = match(receiver, hint, use)
            tasks.append({"finding": finding, "x": reader_inputs(scores, hint), "y": y[rr], "c": c,
                          "positives": int(y[sr].sum()), "bytes": len(json.dumps(hint)),
                          "single": {n: auroc(y[rr], scores[n].cpu().numpy()) for n in SCORES}})
    return tasks


def fit_reader(tasks):
    return Reader().fit([t["x"] for t in tasks], [t["y"] for t in tasks])


def main():
    table = load_table()
    public = split(table, 0)["public"]
    results, best = {}, None
    for ridge in [3.0, 10.0, 30.0, 100.0]:
        tasks = practice_tasks(table, public, ridge)
        for t in tasks:
            reader = fit_reader([o for o in tasks if o["finding"] != t["finding"]])
            p = reader.model.predict_proba(t["x"])[:, 1]
            t["reader"], t["mean_p"] = auroc(t["y"], p), float(p.mean())
        mean = float(np.mean([t["reader"] for t in tasks]))
        singles = {n: round(float(np.mean([t["single"][n] for t in tasks])), 3) for n in SCORES}
        print(f"ridge {ridge}: reader {mean:.4f} singles {singles}", flush=True)
        results[ridge] = mean
        if best is None or mean > best[0]:
            best = (mean, ridge, tasks)
    _, ridge, tasks = best
    for t in tasks:
        print(f"{t['finding']:20s} n+={t['positives']:5d} c={t['c']:.2f} reader={t['reader']:.3f} "
              f"share={t['y'].mean():.3f} said={t['mean_p']:.3f} bytes={t['bytes']} "
              + " ".join(f"{k}={v:.3f}" for k, v in t["single"].items()), flush=True)
    reader = fit_reader(tasks)
    print("weights", dict(zip(SCORES + [s + "*c" for s in SCORES] + ["size"], reader.model.coef_[0].round(3))))
    with open(cfg.CACHE / "reader.pkl", "wb") as f:
        pickle.dump({"reader": reader, "ridge": ridge}, f)
    summary = [{k: v for k, v in t.items() if k not in ("x", "y")} for t in tasks]
    cfg.RUNS.mkdir(exist_ok=True)
    (cfg.RUNS / "phase0_reader.json").write_text(json.dumps({"by_ridge": results, "ridge": ridge, "tasks": summary}))
    print("PHASE0_READER_DONE", flush=True)


if __name__ == "__main__":
    main()
