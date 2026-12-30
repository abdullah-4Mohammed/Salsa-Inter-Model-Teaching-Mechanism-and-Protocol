# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Size of the full hints, and time and memory of the appearance values."""
import gzip
import json
import time

import numpy as np
import torch

from experiments import settings as cfg
from experiments.common import World
from salsa.eyes import NETWORK, Basis, appearance, load_network

IMAGES = 1000


def main():
    rows = np.sort(World(0).rows["A"][:IMAGES])
    torch.cuda.empty_cache()
    images = np.load(cfg.CACHE / "images_512.npy", mmap_mode="r")[rows]
    packed = np.load(cfg.CACHE / "anatomy.npy", mmap_mode="r")[rows]
    net, basis = load_network(cfg.CACHE / "torch" / "hub"), Basis.load(cfg.CACHE / "eyes_shared.pt")
    appearance(net, images[:48], packed[:48])  # warm-up
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    basis(appearance(net, images, packed))
    seconds = time.time() - start
    out = {"network": NETWORK, "seconds per 1000 images": seconds / IMAGES * 1000, "peak gpu mb": torch.cuda.max_memory_allocated() / 1e6,
           "network size mb": sum(p.numel() * p.element_size() for p in net.parameters()) / 1e6,
           "shared reduction mb": (basis.mean.numel() + basis.axes.numel()) * 4 / 1e6}
    sizes, zipped, steps, exchange = [], [], {}, []
    for seed in cfg.SEEDS + cfg.SET1_SEEDS:
        info = json.loads((cfg.RUNS / f"whole_seed{seed}.json").read_text())
        sent = [v for k, v in info["bytes"].items() if k.startswith("whole|")]
        sizes += sent
        exchange.append(sum(sent))
        for name, s in info["steps"].items():
            if s["times"]:
                steps.setdefault(name, []).append((s["seconds"] / s["times"], s["peak_mb"]))
        zipped += [len(gzip.compress(json.dumps(json.loads((cfg.RUNS / f"hint_whole_{n}_seed{seed}.json").read_text()),
                                                separators=(",", ":")).encode())) for n in cfg.NODES]
    out |= {"hint bytes": [min(sizes), max(sizes)], "hint bytes compressed": [min(zipped), max(zipped)],
            "whole exchange bytes": float(np.mean(exchange)),
            "steps": {k: {"seconds": float(np.mean([a for a, _ in v])), "peak_mb": float(max(b for _, b in v))} for k, v in steps.items()}}
    (cfg.RUNS / "cost_whole.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("COST_WHOLE_DONE")


if __name__ == "__main__":
    main()
