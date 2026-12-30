# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Distillation with less training on the shared public images.

In main_trained the receiver goes over the public images 10 times per finding, which is 30 for three findings.
That number is a setting of these tests, the same as Salsa's learning step, and not something distillation needs.
Here it is run with fewer passes, with nothing else changed:
2 or 5 passes per finding (6 or 15 in all), and 6 passes in which a receiver learns all of its new findings together.
"""
import sys

import numpy as np

from experiments import settings as cfg
from experiments.common import World
from experiments.main_trained import chosen_way
from experiments.metrics import auroc
from experiments.nets import fit, predict

EACH = (2, 5)     # passes per finding, one finding after the other
TOGETHER = 6      # passes for all new findings of a receiver in one go


def main(seed):
    _, way = chosen_way()
    way = {k: v for k, v in way.items() if k not in ("style", "epochs")}
    path = cfg.RUNS / f"passes_seed{seed}.npz"
    out = dict(np.load(path)) if path.exists() else {}
    world = World(seed)
    public, test = world.rows["public"], world.rows["test"]
    given = {s: 1 / (1 + np.exp(-predict(world.train_node(s), world.images, public)[:, 0])) for s in cfg.NODES}

    def learn(receiver, senders, passes):
        """Trains a separate copy of the receiver's model on the senders' answers. One column of test scores each."""
        copy = world.train_node(receiver)
        copy.new_head("own", len(senders))
        fit(copy, world.images, public, np.stack([given[s] for s in senders], 1), seed=seed, epochs=passes, **way)
        return np.float32(predict(copy, world.images, test))

    for r in cfg.NODES:
        senders = [s for s in cfg.NODES if s != r]
        jobs = [(f"distil_{n}_each", [s], n) for n in EACH for s in senders] + [(f"distil_{TOGETHER}_together", senders, TOGETHER)]
        for tag, group, passes in jobs:
            if all(f"{tag}|{s}>{r}" in out for s in group):
                continue
            scores = learn(r, group, passes)
            for k, s in enumerate(group):
                out[f"{tag}|{s}>{r}"] = scores[:, k]
                print(f"{s}>{r}", cfg.NODE_FINDING[s], tag, round(auroc(world.labels(cfg.NODE_FINDING[s], test), scores[:, k]), 3), flush=True)
            np.savez_compressed(path, **out)
    print(f"DISTIL_PASSES_DONE_{seed}", flush=True)


if __name__ == "__main__":
    for s in [int(a) for a in sys.argv[1:]] or cfg.SET2_SEEDS:
        main(s)
