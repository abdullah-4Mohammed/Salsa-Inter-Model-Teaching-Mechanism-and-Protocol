# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Learns the visual words on public images and describes every image with them."""
import sys
import time

import numpy as np
import torch

from experiments import settings as cfg
from experiments.data import load_images, load_table, split
from experiments.nets import DEVICE, TaskModel, to_input
from experiments.phase0_networks import FOLDS
from salsa.describe import DescriptorNet
from salsa.words import learn_words, word_fields

COUNT = 48


def descriptor(name, outputs):
    net = DescriptorNet(TaskModel("resnet50_fine", 1), outputs).to(DEVICE, memory_format=torch.channels_last)
    net.load_state_dict(torch.load(cfg.CACHE / f"descriptor_{name}.pt"))
    return net.eval()


def main():
    table = load_table()
    images = torch.from_numpy(np.array(load_images(table))).to(DEVICE)
    packed = np.load(cfg.CACHE / "anatomy.npy", mmap_mode="r")
    public = split(table, 0)["public"]
    for name, hidden in [(f"fold{k}", f) for k, f in enumerate(FOLDS)] + [("full", [])]:
        out = cfg.CACHE / f"words_{name}.npy"
        if out.exists():
            continue
        start = time.time()
        net = descriptor(name, len(cfg.PUBLIC_FINDINGS) - len(hidden))
        words = learn_words(net, images, packed, public, to_input, COUNT)
        torch.save(words.cpu(), cfg.CACHE / f"words_{name}.pt")
        rows = np.arange(len(table)) if name == "full" else public
        np.save(out, word_fields(net, words, images, packed, rows, to_input))
        print(f"words {name} in {time.time() - start:.0f}s", flush=True)
    print("WORDS_DONE", flush=True)


if __name__ == "__main__":
    main()
