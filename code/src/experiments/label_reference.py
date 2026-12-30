# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Fairer upper reference: the receiver trains its whole network on its own true labels.

The reference in main_exchange trains only the isolated last stage on yes/no labels, which understates what
local labels can do. Both are reported.
"""
import sys

import numpy as np

from experiments import settings as cfg
from experiments.common import World, transfers
from experiments.dev_learning import load_start
from experiments.metrics import auroc
from experiments.nets import fit


def main(seed):
    world = World(seed)
    out = {}
    for s, r, finding in transfers():
        model = load_start(cfg.NODE_ARCH[r], len(cfg.PUBLIC_FINDINGS))
        model.new_head("own")
        fit(model, world.images, world.rows[r], world.labels(finding, world.rows[r]), epochs=5, seed=seed)
        out[f"own_labels_whole|{s}>{r}"] = world.score_test(model)
        print(f"{s}>{r}", finding, round(auroc(world.labels(finding, world.rows["test"]),
                                               out[f"own_labels_whole|{s}>{r}"]), 3), flush=True)
    np.savez_compressed(cfg.RUNS / f"labels_seed{seed}.npz", **{k: np.float32(v) for k, v in out.items()})
    print(f"LABEL_REFERENCE_DONE_{seed}", flush=True)


if __name__ == "__main__":
    for s in [int(a) for a in sys.argv[1:]] or cfg.SEEDS:
        main(s)
