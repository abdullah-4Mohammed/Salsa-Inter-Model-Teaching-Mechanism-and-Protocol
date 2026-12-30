# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Reduces the original NIH images (1024 x 1024) to 512 x 512, in the same order as the image table.

Needs the original set as one archive at raw/nih-full/data.zip.
"""
import io
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from experiments import settings as cfg
from experiments.data import load_table

SIZE = 512
ARCHIVE = cfg.ROOT / "raw" / "nih-full" / "data.zip"
OUT = cfg.CACHE / f"images_{SIZE}.npy"


def part(items):
    """Reads and writes one share of the images. Returns the rows that could not be read."""
    out, bad = np.load(OUT.with_suffix(".tmp.npy"), mmap_mode="r+"), []
    with zipfile.ZipFile(ARCHIVE) as z:
        for row, path in items:
            try:
                with Image.open(io.BytesIO(z.read(path))) as im:
                    out[row] = np.asarray(im.convert("L").resize((SIZE, SIZE), Image.Resampling.BOX))
            except (OSError, zipfile.BadZipFile):
                bad.append(row)
    return bad


def main():
    if not OUT.exists():
        table = load_table()
        with zipfile.ZipFile(ARCHIVE) as z:
            paths = {p.rsplit("/", 1)[-1]: p for p in z.namelist() if p.endswith(".png")}
        items = [(row, paths[name]) for row, name in enumerate(table["image"]) if name in paths]
        print("images in the archive", len(paths), "matched", len(items), "of", len(table), flush=True)
        np.lib.format.open_memmap(OUT.with_suffix(".tmp.npy"), "w+", np.uint8, (len(table), SIZE, SIZE)).flush()
        shares, bad = [items[k:k + 1000] for k in range(0, len(items), 1000)], []
        with ProcessPoolExecutor(7) as pool:
            for k, b in enumerate(pool.map(part, shares)):
                bad += b
                if k % 20 == 0:
                    print("shares done", k + 1, "of", len(shares), flush=True)
        print("unreadable", len(bad), flush=True)
        OUT.with_suffix(".tmp.npy").rename(OUT)
    small, large = np.load(cfg.CACHE / "images.npy", mmap_mode="r"), np.load(OUT, mmap_mode="r")
    pick = np.random.default_rng(0).choice(len(small), 200, replace=False)
    alike = []
    for row in pick:
        a = np.asarray(Image.fromarray(np.array(large[row])).resize((224, 224), Image.Resampling.BOX), float)
        alike.append(np.corrcoef(a.ravel(), np.asarray(small[row], float).ravel())[0, 1])
    print("same picture as the small copy, correlation: median", round(float(np.median(alike)), 4), "lowest", round(float(min(alike)), 4))
    print("LARGE_IMAGES_DONE", flush=True)


if __name__ == "__main__":
    main()
