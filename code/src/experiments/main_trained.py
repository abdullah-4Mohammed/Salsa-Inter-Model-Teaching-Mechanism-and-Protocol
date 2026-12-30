# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Main run with the way of learning chosen in dev_trained.

The receiver learns the new group in a separate copy of its whole network, so its working model is never
changed. Distillation gets exactly the same freedom, so the comparison stays fair. The numbers of a
receiver that learns in a separate last stage are in main_exchange.
"""
import json
import sys

import numpy as np

from experiments import settings as cfg
from experiments.common import World, transfers
from experiments.dev_trained import WAYS
from experiments.main_exchange import scrambled
from experiments.metrics import auroc
from experiments.nets import fit, predict
from salsa.learn import soft_targets


def chosen_way():
    """The best separate-copy recipe on public findings."""
    results = json.loads((cfg.RUNS / "dev_trained.json").read_text())
    names = [n for n in WAYS if WAYS[n]["train_trunk"]]
    best = max(names, key=lambda n: np.mean([r[n] for r in results]))
    return best, dict(WAYS[best])


def main(seed, lean=False):
    """lean: without the control hints."""
    name, way = chosen_way()
    style = way.pop("style")
    print("way of learning:", name, flush=True)
    path = cfg.RUNS / f"trained_seed{seed}.npz"
    out = dict(np.load(path)) if path.exists() else {}
    world = World(seed)
    public = world.rows["public"]
    given = {}

    def learn(receiver, rows, target, weight=None):
        """Trains a separate copy of the receiver's model and scores the test images."""
        copy = world.train_node(receiver)
        copy.new_head("own")
        fit(copy, world.images, rows, target, weight, seed=seed, **way)
        return np.float32(world.score_test(copy))

    for s, r, finding in transfers():
        key = f"{s}>{r}"
        hint = json.loads((cfg.RUNS / f"hint_{s}_seed{seed}.json").read_text())
        other = next(n for n in cfg.NODES if n not in (s, r))
        wrong = {**json.loads((cfg.RUNS / f"hint_{other}_seed{seed}.json").read_text()),
                 "confidence": hint["confidence"], "size_band": hint["size_band"]}
        jobs = {}
        tests = [("salsa_copy", hint), ("scrambled_copy", scrambled(hint, seed)), ("wrong_copy", wrong)]
        for tag, h in tests[:1] if lean else tests:
            jobs[tag] = lambda h=h: learn(r, world.rows[r], *soft_targets(world.read(r, h)[0], h, style))

        def distil():
            if s not in given:
                given[s] = 1 / (1 + np.exp(-predict(world.train_node(s), world.images, public)[:, 0]))
            return learn(r, public, given[s])
        jobs["distil_copy"] = distil
        for tag, job in jobs.items():
            if f"{tag}|{key}" not in out:
                out[f"{tag}|{key}"] = job()
                np.savez_compressed(path, **out)
        y = world.labels(finding, world.rows["test"])
        print(key, finding, {t: round(auroc(y, out[f"{t}|{key}"]), 3) for t in jobs}, flush=True)
    print(f"TRAINED_DONE_{seed}", flush=True)


if __name__ == "__main__":
    for s in [int(a) for a in sys.argv[1:] if a.isdigit()] or cfg.SEEDS:
        main(s, "lean" in sys.argv)
