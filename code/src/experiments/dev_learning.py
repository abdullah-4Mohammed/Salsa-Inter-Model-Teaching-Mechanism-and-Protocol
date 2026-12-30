# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Chooses how the receiver learns from soft targets, using public findings only.

No target finding, node data or test data is touched here.
"""
import json
import pickle
import sys

import numpy as np
import torch

from experiments import settings as cfg
from experiments.data import holdout, load_images, load_table, split
from experiments.metrics import auroc
from experiments.nets import DEVICE, TaskModel, fit, predict
from experiments.phase0_networks import FOLDS
from experiments.phase0_reader import practice_views
from salsa.hint import build, measure_confidence
from salsa.learn import soft_targets
from salsa.reader import Reader, match, reader_inputs

PRACTICE = ["Emphysema", "Nodule", "Consolidation", "Edema", "Pleural_Thickening"]


def load_start(arch, outputs, name=None):
    model = TaskModel(arch, outputs).to(DEVICE, memory_format=torch.channels_last)
    model.load_state_dict(torch.load(cfg.CACHE / f"start_{arch}{'_' + name if name else ''}.pt"))
    return model


def main(recipes):
    table = load_table()
    images = torch.from_numpy(np.array(load_images(table))).to(DEVICE)
    public = split(table, 0)["public"]
    with open(cfg.CACHE / "reader.pkl", "rb") as f:
        ridge = pickle.load(f)["ridge"]
    tasks = []
    for fold, hidden, sender, receiver, sr, rr in practice_views(table, public, ridge):
        for finding in hidden:
            y = table[finding].to_numpy()
            c, _ = measure_confidence(sender, y[sr], finding, "a")
            hint = build(sender, y[sr], finding, "a", label=finding, confidence=c)
            tasks.append((fold, finding, hint, reader_inputs(match(receiver, hint), hint), y[rr], rr))
    results = []
    for fold, finding, hint, x, y, rr in tasks[:len(tasks) // 2]:
        if finding not in PRACTICE:
            continue
        rest = [t for t in tasks if t[1] != finding]
        chance = Reader().fit([t[3] for t in rest], [t[4] for t in rest]).model.predict_proba(x)[:, 1]
        train, test = holdout(table, rr, 0.35, 5)
        where = {r: k for k, r in enumerate(rr)}
        tr, te = [np.array([where[r] for r in part]) for part in (train, test)]
        seen = len(cfg.PUBLIC_FINDINGS) - len(FOLDS[fold])
        row = {"finding": finding, "hint": auroc(y[te], chance[te])}
        recipes_all = {
            "chance": dict(style="chance"), "ranked": dict(style="ranked"),
            "ranked_whole": dict(style="ranked", train_trunk=True),
            "ranked_long": dict(style="ranked", epochs=10), "two_rounds": dict(style="ranked", rounds=2),
        }
        for name in recipes:
            r = dict(recipes_all[name])
            style, rounds = r.pop("style"), r.pop("rounds", 1)
            r.setdefault("epochs", 5)
            r.setdefault("train_trunk", False)
            p = chance[tr]
            for k in range(rounds):
                if k:  # each half is judged by a model trained on the other half
                    own = np.zeros(len(tr))
                    half = np.random.default_rng(k).random(len(tr)) < 0.5
                    for part in (half, ~half):
                        m = load_start("resnet18", seen, f"fold{fold}")
                        m.add_part("new")
                        t, w = soft_targets(p[part], hint, style)
                        fit(m, images, train[part], t, w, "new", seed=k, **r)
                        own[~part] = predict(m, images, train[~part], "new")[:, 0]
                    z = lambda v: (np.argsort(np.argsort(v)) + 0.5) / len(v)
                    p = (z(own) + z(p)) / 2
                m = load_start("resnet18", seen, f"fold{fold}")
                m.add_part("new")
                t, w = soft_targets(p, hint, style)
                fit(m, images, train, t, w, "new", seed=k, **r)
            row[name] = auroc(y[te], predict(m, images, test, "new")[:, 0])
        m = load_start("resnet18", seen, f"fold{fold}")
        m.add_part("new")
        fit(m, images, train, y[tr], tag="new", epochs=5, train_trunk=False)
        row["own_labels"] = auroc(y[te], predict(m, images, test, "new")[:, 0])
        print({k: v if isinstance(v, str) else round(v, 3) for k, v in row.items()}, flush=True)
        results.append(row)
    print("mean", {k: round(float(np.mean([r[k] for r in results])), 4) for k in results[0] if k != "finding"})
    (cfg.RUNS / "dev_learning.json").write_text(json.dumps(results))
    print("DEV_LEARNING_DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["chance", "ranked", "ranked_whole", "ranked_long", "two_rounds"])
