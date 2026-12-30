# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Prepares the data once: reads the images and finds the anatomy in each."""
import time

import numpy as np

from experiments import settings as cfg
from experiments.data import load_images, load_table, split
from salsa.anatomy import segment, unpack


def main():
    cfg.CACHE.mkdir(parents=True, exist_ok=True)
    table = load_table()
    start = time.time()
    images = load_images(table)
    print(f"images {images.shape} in {time.time() - start:.0f}s", flush=True)
    path = cfg.CACHE / "anatomy.npy"
    if not path.exists():
        start = time.time()
        np.save(path, segment(images))
        print(f"anatomy in {time.time() - start:.0f}s", flush=True)
    share = unpack(np.load(path, mmap_mode="r")[:2000]).mean((0, 2, 3))
    print("mean share of the image per structure:", share.round(3), flush=True)
    for seed in cfg.SEEDS:
        rows = split(table, seed)
        for name, r in rows.items():
            counts = table.iloc[r][cfg.TARGETS].sum().astype(int).to_dict()
            print(seed, name, len(r), counts, flush=True)
    print("PREPARE_DONE", flush=True)


if __name__ == "__main__":
    main()
