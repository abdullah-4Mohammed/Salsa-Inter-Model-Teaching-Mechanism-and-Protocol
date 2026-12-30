# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Two follow-up questions on cost: manifests with small batches, and message sizes after compression."""
import json
import zlib

import numpy as np
import torch

from experiments import settings as cfg
from experiments.common import Meter, World
from experiments.cost import SAMPLE
from experiments.nets import DEVICE, TaskModel, predict, to_input
from salsa.anatomy import segment
from salsa.describe import DESCRIPTORS, DescriptorNet
from salsa.manifest import base_fields, evidence_fields


def main():
    world, meter, out = World(0), Meter(), {}
    rows = world.rows["B"]
    pick = rows[:SAMPLE]
    cpu = world.images[torch.as_tensor(pick).to(DEVICE)].cpu().numpy()
    small = torch.from_numpy(cpu).to(DEVICE)
    t = world.table.iloc[pick]
    for batch in (4, 16, 48):
        torch.cuda.empty_cache()
        with meter(f"batch {batch}"):
            packed = segment(cpu, batch=batch)
            base_fields(cpu, packed, t["age"], t["male"], t["ap_view"], batch=batch)
            net = DescriptorNet(TaskModel("resnet50_fine", 1), len(DESCRIPTORS)).to(DEVICE)
            net.load_state_dict(torch.load(cfg.CACHE / "descriptor_full.pt"))
            evidence_fields(net.eval(), small, packed, np.arange(SAMPLE), to_input, batch=batch)
        step = meter.steps[f"batch {batch}"]
        out[f"manifests, batch {batch}"] = {"milliseconds per image": 1000 * step["seconds"] / SAMPLE,
                                            "peak MB": step["peak_mb"]}
    for n in cfg.NODES:
        text = (cfg.RUNS / f"hint_{n}_seed0.json").read_bytes()
        p = 1 / (1 + np.exp(-predict(world.train_node(n), world.images, world.rows["public"])[:, 0]))
        rounded = np.round(p * 255).astype(np.uint8).tobytes()
        out[f"sender {n}"] = {"hint": len(text), "hint compressed": len(zlib.compress(text, 9)),
                              "predictions": p.astype(np.float32).nbytes,
                              "predictions rounded to one byte and compressed": len(zlib.compress(rounded, 9))}
    (cfg.RUNS / "cost_extra.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), "COST_EXTRA_DONE", flush=True)


if __name__ == "__main__":
    main()
