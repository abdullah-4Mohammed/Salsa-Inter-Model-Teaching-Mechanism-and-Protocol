# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Main run: the six transfers with the full hints, with appearance values and both sets of averages.

Everything was fixed before this run: fields and smoothing (vocabulary trials), reader (phase0_whole), way of
learning (dev_trained) and the weight of the trained copy (dev_whole), all on public findings.
"""
import json
import sys

import numpy as np
import torch

from baselines import methods
from experiments import settings as cfg
from experiments.common import World, transfers
from experiments.main_exchange import scrambled
from experiments.main_trained import chosen_way
from experiments.metrics import auroc
from experiments.nets import fit
from salsa.learn import soft_targets


def chosen_share():
    """The weight of the trained copy next to the stored hint that did best on public findings."""
    results = json.loads((cfg.RUNS / "dev_whole.json").read_text())
    return float(max((k for k in results[0] if k != "finding"), key=lambda k: np.mean([r[k][0] for r in results])))


def main(seed):
    path = cfg.RUNS / f"whole_seed{seed}.npz"
    out = dict(np.load(path)) if path.exists() else {}
    world, info = World(seed, whole=True), {"bytes": {}, "confidence": {}}
    _, way = chosen_way()
    style, hints = way.pop("style"), {}
    for n in cfg.NODES:
        with world.meter("build_hint"):
            hints[n], parts = world.make_hint(n)
        info["confidence"][n] = {"value": hints[n]["confidence"], **parts}
        (cfg.RUNS / f"hint_whole_{n}_seed{seed}.json").write_text(json.dumps(hints[n]))
    for s, r, finding in transfers():
        key, y = f"{s}>{r}", world.labels(finding, world.rows["test"])
        packet = world.nodes[s].hint(hints[s])
        hint = world.nodes[r].receive(packet)[0]["body"]
        info["bytes"][f"whole|{key}"] = len(packet)
        other = next(n for n in cfg.NODES if n not in (s, r))
        wrong = {**hints[other], "confidence": hint["confidence"], "size_band": hint["size_band"]}
        with world.meter("read_hint"):
            own, out[f"whole_hint|{key}"] = world.read(r, hint)
        for name, h in (("whole_scrambled_hint", scrambled(hint, seed)), ("whole_wrong_hint", wrong)):
            out[f"{name}|{key}"] = world.read(r, h)[1]
        with world.meter("same_fields"):
            scores, size = methods.same_fields(world, s, r, finding)
        for name in scores:
            out[f"{name}|{key}"], info["bytes"][f"{name}|{key}"] = scores[name], size[name]
        if f"whole_copy|{key}" not in out:
            views, world.views = world.views, {}  # makes room for training
            del views
            torch.cuda.empty_cache()
            copy = world.train_node(r)
            copy.new_head("own")
            with world.meter(f"learn_{cfg.NODE_ARCH[r]}"):
                t, w = soft_targets(own, hint, style)
                fit(copy, world.images, world.rows[r], t, w, seed=seed, **way)
            out[f"whole_copy|{key}"] = world.score_test(copy)
            del copy
        np.savez_compressed(path, **{k: np.float32(v) for k, v in out.items()})
        print(key, finding, {k.split("|")[0]: round(auroc(y, v), 3) for k, v in out.items() if k.endswith(key)}, flush=True)
    info["steps"] = world.meter.steps
    (cfg.RUNS / f"whole_seed{seed}.json").write_text(json.dumps(info))
    print(f"MAIN_WHOLE_DONE_{seed}", flush=True)


if __name__ == "__main__":
    for s in [int(a) for a in sys.argv[1:]] or cfg.SEEDS + cfg.SET1_SEEDS:
        main(s)
