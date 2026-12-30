# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""On public findings only: how much should the trained copy count next to the stored hint?

The way of learning is the one chosen in dev_learning and dev_trained.
"""
import json

import numpy as np
import torch

from experiments import settings as cfg
from experiments.data import holdout, load_images, load_table, split
from experiments.dev_learning import load_start
from experiments.main_trained import chosen_way
from experiments.metrics import full
from experiments.nets import DEVICE, fit, predict
from experiments.phase0_networks import FOLDS
from experiments.phase0_whole import practice_whole
from salsa.hint import build, measure_confidence
from salsa.learn import soft_targets
from salsa.reader import Reader, match_whole, reader_inputs

SHARES = [0.0, 0.25, 0.5, 0.75, 1.0]  # weight of the trained copy


def ranks(v):
    return (np.argsort(np.argsort(v)) + 0.5) / len(v)


def main():
    table = load_table()
    public = split(table, 0)["public"]
    tasks = []
    for fold, hidden, sender, receiver, sr, rr in practice_whole(table, public):
        for finding in hidden:
            y = table[finding].to_numpy()
            c, _ = measure_confidence(sender, y[sr], finding, "a")
            hint = build(sender, y[sr], finding, "a", label=finding, confidence=c)
            tasks.append((fold, finding, hint, reader_inputs(match_whole(receiver, hint), hint), y[rr], rr))
    del sender, receiver
    torch.cuda.empty_cache()
    images = torch.from_numpy(np.array(load_images(table)[public])).to(DEVICE)
    place = {r: k for k, r in enumerate(public)}
    _, way = chosen_way()
    style, results, done = way.pop("style"), [], set()
    for fold, finding, hint, x, y, rr in tasks:
        if finding in done:  # one direction per finding
            continue
        done.add(finding)
        rest = [t for t in tasks if t[1] != finding]
        chance = Reader().fit([t[3] for t in rest], [t[4] for t in rest]).model.predict_proba(x)[:, 1]
        train, test = holdout(table, rr, 0.35, 5)
        where = {r: k for k, r in enumerate(rr)}
        tr, te = [np.array([where[r] for r in part]) for part in (train, test)]
        m = load_start("resnet18", len(cfg.PUBLIC_FINDINGS) - len(FOLDS[fold]), f"fold{fold}")
        m.add_part("new")
        t, w = soft_targets(chance[tr], hint, style)
        fit(m, images, np.array([place[r] for r in train]), t, w, "new", keep=False, **way)
        s = predict(m, images, np.array([place[r] for r in test]), "new")[:, 0]
        row = {"finding": finding}
        for share in SHARES:
            v = full(y[te], share * ranks(s) + (1 - share) * ranks(chance[te]), float(y[te].mean()))
            row[str(share)] = [v["auroc"], v["recall_at_90_specificity"]]
        print(finding, {k: [round(a, 3) for a in v] for k, v in row.items() if k != "finding"}, flush=True)
        results.append(row)
        (cfg.RUNS / "dev_whole.json").write_text(json.dumps(results))
    print("mean", {str(k): np.mean([r[str(k)] for r in results], 0).round(4).tolist() for k in SHARES})
    print("DEV_WHOLE_DONE", flush=True)


if __name__ == "__main__":
    main()
