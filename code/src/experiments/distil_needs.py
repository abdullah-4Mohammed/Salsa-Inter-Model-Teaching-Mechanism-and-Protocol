# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""How much does distillation depend on the shared public images both sides must hold?

The same number of training steps is given whatever the size of the shared set. The receiver is the smallest
network, learning in a separate copy, as in the "whole network" rows of mechanism_learning.
"""
import json

import numpy as np

from experiments import settings as cfg
from experiments.mechanism_learning import PAIRS
from experiments.common import World
from experiments.dev_learning import load_start
from experiments.metrics import auroc
from experiments.nets import fit, predict

SIZES = [500, 2000, 8000, None]
STEPS = 900


def main():
    out = {}
    for seed in cfg.SEEDS:
        world = World(seed)
        order = np.random.default_rng(seed).permutation(world.rows["public"])
        for s, r, finding in PAIRS:
            teacher = world.train_node(s)
            for size in SIZES:
                rows = order[:size]
                given = 1 / (1 + np.exp(-predict(teacher, world.images, rows)[:, 0]))
                pupil = load_start("resnet18", len(cfg.PUBLIC_FINDINGS))
                pupil.add_part("new")
                fit(pupil, world.images, rows, given, tag="new", epochs=max(5, round(STEPS / (len(rows) // 128))), seed=seed)
                score = auroc(world.labels(finding, world.rows["test"]), world.score_test(pupil, "new"))
                out.setdefault(finding, {}).setdefault(f"{len(rows)} shared images", []).append(score)
            print(seed, finding, {k: round(v[-1], 3) for k, v in out[finding].items()}, flush=True)
            (cfg.RUNS / "distil_needs.json").write_text(json.dumps(out))
    print("DISTIL_NEEDS_DONE", flush=True)


if __name__ == "__main__":
    main()
