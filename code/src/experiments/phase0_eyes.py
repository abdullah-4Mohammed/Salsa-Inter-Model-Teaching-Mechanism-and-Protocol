# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Phase 0: appearance fields of every image, and the shared reduction learned on public images."""
import time

import numpy as np

from experiments import settings as cfg
from experiments.data import load_table, split
from salsa.eyes import LOOKS, WIDTH, Basis, appearance, load_network

EXAMPLES = 12000  # public images the reduction is learned on


def look_fields(rows):
    """Arguments that add the appearance fields of these images to a View."""
    return {"looks": np.load(cfg.CACHE / "look_fields.npy", mmap_mode="r")[rows], "look_names": LOOKS}


def main():
    table = load_table()
    path = cfg.CACHE / "eyesL_pool.npy"
    if not path.exists():
        start, part = time.time(), path.with_suffix(".tmp.npy")
        out = np.lib.format.open_memmap(part, "w+", np.float16, (len(table), 16, WIDTH))
        appearance(load_network(cfg.CACHE / "torch" / "hub"), np.load(cfg.CACHE / "images_512.npy", mmap_mode="r"),
                   np.load(cfg.CACHE / "anatomy.npy", mmap_mode="r"), out=out)
        out.flush()
        part.rename(path)
        print(f"appearance of {len(table)} images in {time.time() - start:.0f}s", flush=True)
    cells = np.load(path, mmap_mode="r")
    public = split(table, 0)["public"]
    pick = np.sort(np.random.default_rng(0).choice(public, EXAMPLES, replace=False))
    basis = Basis.fit(cells[pick])
    basis.save(cfg.CACHE / "eyes_shared.pt")
    looks = basis(cells)
    np.save(cfg.CACHE / "look_fields.npy", looks)
    print("look fields", looks.shape, flush=True)
    print("PHASE0_EYES_DONE", flush=True)


if __name__ == "__main__":
    main()
