# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Processing time, peak memory and bytes sent, measured the same way for every method.

Every node uses the smallest network and nothing is kept in memory between steps, so that the numbers
compare the methods and not our shortcuts. The anatomy and descriptor steps, which Salsa needs once per
image, are timed on a sample and scaled to the node's images.
"""
import json
import time

import numpy as np
import torch

from baselines import methods
from experiments import settings as cfg
from experiments.common import RECIPE, Meter, World
from experiments.dev_learning import load_start
from experiments.main_trained import chosen_way
from experiments.nets import DEVICE, TaskModel, fit, predict, size_in_bytes, to_input
from salsa.anatomy import segment
from salsa.describe import DESCRIPTORS, DescriptorNet
from salsa.learn import soft_targets
from salsa.manifest import base_fields, evidence_fields

SAMPLE = 960
ROUNDS = 15


def main():
    world, meter = World(0), Meter()
    sender, receiver = "A", "B"
    rows = world.rows[receiver]
    pick = rows[:SAMPLE]
    cpu = world.images[torch.as_tensor(pick).to(DEVICE)].cpu().numpy()
    with meter("salsa manifests, sample"):
        packed = segment(cpu)
        t = world.table.iloc[pick]
        base_fields(cpu, packed, t["age"], t["male"], t["ap_view"])
        net = DescriptorNet(TaskModel("resnet50_fine", 1), len(DESCRIPTORS)).to(DEVICE)
        net.load_state_dict(torch.load(cfg.CACHE / "descriptor_full.pt"))
        evidence_fields(net.eval(), world.images[torch.as_tensor(pick).to(DEVICE)], packed, np.arange(SAMPLE), to_input)
    del net
    torch.cuda.empty_cache()
    world.view(sender), world.view(receiver)
    with meter("salsa build hint"):
        hint, _ = world.make_hint(sender)
    with meter("salsa read hint"):
        chance, _ = world.read(receiver, hint)
    packet = world.nodes[sender].hint(hint)
    world.nodes[receiver].receive(packet)

    def learner():
        m = load_start("resnet18", len(cfg.PUBLIC_FINDINGS))
        m.add_part("new")
        return m
    target, weight = soft_targets(chance, hint, RECIPE["style"])
    pupil = learner()
    with meter("salsa learn"):
        fit(pupil, world.images, rows, target, weight, "new", epochs=RECIPE["epochs"], train_trunk=False, keep=False)
    way = chosen_way()[1]
    style = way.pop("style")
    target, weight = soft_targets(chance, hint, style)
    pupil = learner()
    with meter("salsa learn, separate copy"):
        fit(pupil, world.images, rows, target, weight, "new", **way)
    teacher, public, pupil = world.train_node(sender), world.rows["public"], learner()
    with meter("distillation"):
        p = 1 / (1 + np.exp(-predict(teacher, world.images, public)[:, 0]))
        fit(pupil, world.images, public, p, tag="new", epochs=5, train_trunk=False, keep=False)
    pupil = learner()
    with meter("distillation, separate copy"):
        fit(pupil, world.images, public, p, tag="new", **way)
    start = time.time()
    with meter("federated averaging"):
        _, per_round, _ = methods.federated_averaging(world, ROUNDS)
    steps = meter.steps
    scale = len(rows) / SAMPLE
    out = {
        "images at the receiver": len(rows),
        "salsa": {"seconds, manifests (once per image)": steps["salsa manifests, sample"]["seconds"] * scale,
                  "seconds, hint and learning": sum(steps[k]["seconds"] for k in
                                                    ("salsa build hint", "salsa read hint", "salsa learn")),
                  "seconds, hint and learning in a separate copy": sum(steps[k]["seconds"] for k in (
                      "salsa build hint", "salsa read hint", "salsa learn, separate copy")),
                  "peak MB, learning in a separate copy": steps["salsa learn, separate copy"]["peak_mb"],
                  "peak MB, manifests": steps["salsa manifests, sample"]["peak_mb"],
                  "peak MB, hint": max(steps[k]["peak_mb"] for k in ("salsa build hint", "salsa read hint")),
                  "peak MB, learning": steps["salsa learn"]["peak_mb"], "bytes": len(packet)},
        "distillation": {"seconds": steps["distillation"]["seconds"], "peak MB": steps["distillation"]["peak_mb"],
                         "seconds, separate copy": steps["distillation, separate copy"]["seconds"],
                         "peak MB, separate copy": steps["distillation, separate copy"]["peak_mb"],
                         "bytes": int(p.astype(np.float32).nbytes)},
        "federated averaging": {"seconds, all three nodes": time.time() - start, "rounds": ROUNDS,
                                "peak MB": steps["federated averaging"]["peak_mb"], "bytes": per_round * ROUNDS,
                                "bytes per round": per_round},
        "model transfer": {"bytes": size_in_bytes(teacher.state_dict())},
    }
    (cfg.RUNS / "cost.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), "COST_DONE", flush=True)


if __name__ == "__main__":
    main()
