# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Main run: six transfers with Salsa, its control hints, and every comparison method."""
import json
import sys

import numpy as np
import torch

from baselines import methods
from experiments import settings as cfg
from experiments.common import World, transfers
from experiments.dev_learning import load_start
from experiments.metrics import auroc
from experiments.nets import fit, predict, size_in_bytes


def scrambled(hint, seed):
    """Same numbers in the wrong places: a control with the same size and shape but no meaning."""
    rng = np.random.default_rng(seed)
    out = json.loads(json.dumps(hint))

    def mix(named):
        names = list(named)
        return dict(zip(names, [named[names[i]] for i in rng.permutation(len(names))]))
    out["expected_effect"], out["distinguishing"]["values"] = mix(out["expected_effect"]), mix(out["distinguishing"]["values"])
    out["manifests"] = [mix(m) for m in out["manifests"]]
    cells = rng.permutation(len(out["localisation"]))
    out["localisation"] = [out["localisation"][i] for i in cells]
    rows = list(out["evidence"].values())
    out["evidence"] = {n: [rows[j][i] for i in rng.permutation(len(rows[j]))]
                       for n, j in zip(out["evidence"], rng.permutation(len(rows)))}
    if "looks" in out:  # appearance values and the second set of averages
        opinion = out["opinion"]
        opinion["expected_effect"] = mix(opinion["expected_effect"])
        for part, name in ((out, "looks"), (opinion, "evidence"), (opinion, "looks")):
            rows = list(part[name].values())
            part[name] = {n: [rows[j][i] for i in rng.permutation(len(rows[j]))]
                          for n, j in zip(part[name], rng.permutation(len(rows)))}
    return out


def main(seed, lean=False):
    """lean: only the basic hint and the methods it is compared with, without control hints."""
    world = World(seed)
    test = world.rows["test"]
    scores, info = {}, {"bytes": {}, "confidence": {}, "phase2": {}}
    models = {n: world.train_node(n) for n in cfg.NODES}
    hints = {}
    for n in cfg.NODES:
        scores[f"own|{n}"] = world.score_test(models[n])
        with world.meter("salsa_build_hint"):
            hints[n], parts = world.make_hint(n)
        info["confidence"][n] = {"value": hints[n]["confidence"], **parts}
        (cfg.RUNS / f"hint_{n}_seed{seed}.json").write_text(json.dumps(hints[n]))
    print("confidence", info["confidence"], flush=True)

    for s, r, finding in transfers():
        key = f"{s}>{r}"
        packet = world.nodes[s].hint(hints[s])
        message, _ = world.nodes[r].receive(packet)
        info["bytes"][f"salsa|{key}"] = len(packet)
        other = next(n for n in cfg.NODES if n not in (s, r))
        wrong = {**json.loads(json.dumps(hints[other])), "confidence": hints[s]["confidence"],
                 "size_band": hints[s]["size_band"]}
        tests = [("salsa", message["body"]), ("scrambled", scrambled(hints[s], seed)), ("wrong", wrong)]
        for name, hint in tests[:1] if lean else tests:
            with world.meter(f"{name}_read"):
                own, scores[f"{name}_hint|{key}"] = world.read(r, hint)
            with world.meter(f"{name}_learn_{cfg.NODE_ARCH[r]}"):
                world.learn(models[r], r, name, own, hint)
            scores[f"{name}|{key}"] = world.score_test(models[r], name)

        for name, public in (("distil", world.rows["public"]), ("distil_with_targets", world.rows["public_all"])):
            with world.meter(f"distil_learn_{cfg.NODE_ARCH[r]}"):
                info["bytes"][f"{name}|{key}"] = methods.distil(world, models[s], models[r], name, public)
            scores[f"{name}|{key}"] = world.score_test(models[r], name)

        with world.meter("prototype_read"):
            own, scores[f"prototype_hint|{key}"], info["bytes"][f"prototype|{key}"] = \
                methods.prototype(world, s, r, finding)
        if not lean:
            world.learn(models[r], r, "prototype", own, hints[s])
            scores[f"prototype|{key}"] = world.score_test(models[r], "prototype")

        scores[f"model_transfer|{key}"] = scores[f"own|{s}"]
        info["bytes"][f"model_transfer|{key}"] = size_in_bytes(
            {k: v for k, v in models[s].state_dict().items() if k.startswith(("trunk", "parts.own"))})

        models[r].add_part("full")
        with world.meter(f"own_labels_learn_{cfg.NODE_ARCH[r]}"):
            fit(models[r], world.images, world.rows[r], world.labels(finding, world.rows[r]), tag="full",
                epochs=5, train_trunk=False, seed=seed)
        scores[f"own_labels|{key}"] = world.score_test(models[r], "full")
        torch.save({k: v for k, v in models[r].state_dict().items() if "salsa" in k},
                   cfg.CACHE / f"salsa_{s}{r}_seed{seed}.pt")
        for tag in list(models[r].parts):
            if tag != "own":
                del models[r].parts[tag]
        y = world.labels(finding, test)
        print(key, finding, {k.split("|")[0]: round(auroc(y, v), 3) for k, v in scores.items() if k.endswith(key)},
              flush=True)

    with world.meter("fedavg"):
        history, per_round, shared = methods.federated_averaging(world)
    torch.save(shared, cfg.CACHE / f"fedavg_seed{seed}.pt")
    info["bytes"]["fedavg_per_round"] = per_round
    for k, round_scores in enumerate(history):
        for j, finding in enumerate(cfg.TARGETS):
            scores[f"fedavg_round{k + 1}|{finding}"] = round_scores[:, j]
    pooled = load_start("resnet18", len(cfg.PUBLIC_FINDINGS))
    pooled.new_head("own", 3)
    everyone = np.concatenate([world.rows[n] for n in cfg.NODES])
    with world.meter("pooled"):
        fit(pooled, world.images, everyone, world.table[cfg.TARGETS].to_numpy()[everyone], epochs=5, seed=seed)
    p = predict(pooled, world.images, test)
    for j, finding in enumerate(cfg.TARGETS):
        scores[f"pooled|{finding}"] = p[:, j]
        y = world.labels(finding, test)
        print(finding, "fedavg by round", [round(auroc(y, h[:, j]), 3) for h in history],
              "pooled", round(auroc(y, p[:, j]), 3), flush=True)
    info["steps"] = world.meter.steps
    np.savez_compressed(cfg.RUNS / f"main_seed{seed}.npz", rows=test, **{k: np.float32(v) for k, v in scores.items()})
    (cfg.RUNS / f"main_seed{seed}.json").write_text(json.dumps(info))
    print(f"MAIN_DONE_{seed}", flush=True)


if __name__ == "__main__":
    for s in [int(a) for a in sys.argv[1:] if a.isdigit()] or cfg.SEEDS:
        main(s, "lean" in sys.argv)
