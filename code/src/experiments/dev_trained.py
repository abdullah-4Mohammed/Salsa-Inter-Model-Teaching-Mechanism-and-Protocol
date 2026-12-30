# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Can the receiver learn more than matching alone gives? Public findings only.

Two options are compared: learning in a separate copy of the whole network instead of
a separate last stage (the existing skill stays untouched either way), and using the trained model together with
the stored hint. No target finding, node data or test data is touched here.
"""
import json
import pickle

import numpy as np
import torch

from experiments import settings as cfg
from experiments.data import holdout, load_images, load_table, split
from experiments.dev_learning import load_start
from experiments.metrics import auroc
from experiments.nets import DEVICE, fit, predict
from experiments.phase0_networks import FOLDS
from experiments.phase0_reader import practice_views
from salsa.hint import build, measure_confidence
from salsa.learn import soft_targets
from salsa.reader import Reader, match, reader_inputs

WAYS = {"stage_10": dict(style="ranked", train_trunk=False, epochs=10),
        "copy_10": dict(style="ranked", train_trunk=True, epochs=10),
        "copy_chance_10": dict(style="chance", train_trunk=True, epochs=10),
        "copy_20": dict(style="ranked", train_trunk=True, epochs=20)}


def ranks(v):
    return (np.argsort(np.argsort(v)) + 0.5) / len(v)


def main():
    table = load_table()
    public = split(table, 0)["public"]
    images = torch.from_numpy(np.array(load_images(table)[public])).to(DEVICE)  # only the public part, to save memory
    place = {r: k for k, r in enumerate(public)}
    with open(cfg.CACHE / "reader.pkl", "rb") as f:
        ridge = pickle.load(f)["ridge"]
    tasks = []
    for fold, hidden, sender, receiver, sr, rr in practice_views(table, public, ridge):
        for finding in hidden:
            y = table[finding].to_numpy()
            c, _ = measure_confidence(sender, y[sr], finding, "a")
            hint = build(sender, y[sr], finding, "a", label=finding, confidence=c)
            tasks.append((fold, finding, hint, reader_inputs(match(receiver, hint), hint), y[rr], rr))
    torch.cuda.empty_cache()
    results, done = [], set()
    for fold, finding, hint, x, y, rr in tasks:
        if finding in done:  # one direction per finding
            continue
        done.add(finding)
        rest = [t for t in tasks if t[1] != finding]
        chance = Reader().fit([t[3] for t in rest], [t[4] for t in rest]).model.predict_proba(x)[:, 1]
        train, test = holdout(table, rr, 0.35, 5)
        where = {r: k for k, r in enumerate(rr)}
        tr, te = [np.array([where[r] for r in part]) for part in (train, test)]
        seen = len(cfg.PUBLIC_FINDINGS) - len(FOLDS[fold])
        train, test = [np.array([place[r] for r in part]) for part in (train, test)]
        row = {"finding": finding, "positives": int(y[te].sum()), "hint": auroc(y[te], chance[te])}
        for name, way in WAYS.items():
            way = dict(way)
            t, w = soft_targets(chance[tr], hint, way.pop("style"))
            m = load_start("resnet18", seen, f"fold{fold}")
            m.add_part("new")
            fit(m, images, train, t, w, "new", keep=False, **way)
            s = predict(m, images, test, "new")[:, 0]
            row[name] = auroc(y[te], s)
            row[f"{name} with hint"] = auroc(y[te], ranks(s) + ranks(chance[te]))
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
        results.append(row)
        (cfg.RUNS / "dev_trained.json").write_text(json.dumps(results))
    print("mean", {k: round(float(np.mean([r[k] for r in results])), 4) for k in results[0] if k != "finding"})
    print("DEV_TRAINED_DONE", flush=True)


if __name__ == "__main__":
    main()
