# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""The receiver learns from two hints for one finding, instead of one.

The second hint comes from the third node (one source) or from an outside hospital of another health system: Indiana for
cardiomegaly and effusion, CheXpert Plus for pneumothorax, where Indiana has too few cases. Everything else is as in
main_whole. The first hint alone is taken from there, on the same splits.
"""
import sys

import numpy as np
import torch

from experiments import settings as cfg
from experiments.common import World, transfers
from experiments.confirm_outside import outside_view
from experiments.confirm_targets import ranks
from experiments.main_trained import chosen_way
from experiments.metrics import auroc
from experiments.nets import fit
from salsa.hint import build, measure_confidence
from salsa.learn import soft_targets

OUTSIDE = {"Cardiomegaly": "indiana", "Effusion": "indiana", "Pneumothorax": "chexpert"}


def outside_hint(finding, ridge):
    view, labels = outside_view(OUTSIDE[finding], ridge)
    sure = np.flatnonzero(np.isfinite(labels[finding]))
    view, y = view.part(torch.as_tensor(sure, device=view.scalars.device)), labels[finding][sure]
    confidence, _ = measure_confidence(view, y, finding, OUTSIDE[finding])
    return build(view, y, finding, OUTSIDE[finding], label=finding, confidence=confidence)


def main(seed):
    path = cfg.RUNS / f"teachers_seed{seed}.npz"
    out = dict(np.load(path)) if path.exists() else {}
    world = World(seed, whole=True)
    _, way = chosen_way()
    style = way.pop("style")
    far = {f: outside_hint(f, world.ridge) for f in cfg.TARGETS}
    for s, r, finding in transfers():
        key, y = f"{s}>{r}", world.labels(finding, world.rows["test"])
        third = next(n for n in cfg.NODES if n not in (s, r))
        hint = world.make_hint(s, finding)[0]
        first = world.read(r, hint)
        reads = {"two_near": world.read(r, world.make_hint(third, finding)[0]), "two_far": world.read(r, far[finding])}
        world.views.clear()  # makes room for training
        torch.cuda.empty_cache()
        for tag, second in reads.items():
            if f"{tag}_copy|{key}" in out:
                continue
            # the order of the images decides in the ranked style, so the two orders are averaged
            own = (ranks(first[0]) + ranks(second[0])) / 2 if style == "ranked" else (first[0] + second[0]) / 2
            t, w = soft_targets(own, hint, style)
            copy = world.train_node(r)
            copy.new_head("own")
            fit(copy, world.images, world.rows[r], t, w, seed=seed, **way)
            out[f"{tag}_copy|{key}"] = world.score_test(copy)
            out[f"{tag}_hint|{key}"] = ranks(first[1]) + ranks(second[1])
            out[f"{tag}_second|{key}"] = second[1]
            del copy
            np.savez_compressed(path, **{k: np.float32(v) for k, v in out.items()})
        print(key, finding, round(auroc(y, first[1]), 3), {k.split("|")[0]: round(auroc(y, v), 3) for k, v in out.items() if k.endswith(key)}, flush=True)
    print(f"TWO_TEACHERS_DONE_{seed}", flush=True)


if __name__ == "__main__":
    for number in [int(a) for a in sys.argv[1:]] or cfg.SET3_SEEDS:
        main(number)
