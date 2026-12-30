# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Phase 0, first half: networks trained on public data and public findings only.

Produces the starting weights that every method shares, the descriptor network of the feature module,
and practice versions of both in which some public findings are hidden, so that the hint skill can be
learned on findings the networks have never seen.
"""
import time

import numpy as np
import torch

from experiments import settings as cfg
from experiments.data import load_images, load_table, split
from experiments.nets import DEVICE, TaskModel, augment, fit, to_input
from salsa.describe import DescriptorNet, train_descriptors
from salsa.manifest import base_fields, evidence_fields

FOLDS = [["Atelectasis", "Emphysema", "Nodule"], ["Consolidation", "Mass", "Hernia"],
         ["Edema", "Fibrosis", "Infiltration"], ["Pleural_Thickening", "Pneumonia"]]


def main():
    table = load_table()
    images = load_images(table)
    packed = np.load(cfg.CACHE / "anatomy.npy", mmap_mode="r")
    rows = split(table, 0)
    public = rows["public"]
    path = cfg.CACHE / "base_scalars.npy"
    if not path.exists():
        start = time.time()
        scalars, cells = base_fields(images, packed, table["age"], table["male"], table["ap_view"])
        np.save(cfg.CACHE / "base_cells.npy", cells)
        np.save(path, scalars)
        print(f"base fields {scalars.shape} {cells.shape} in {time.time() - start:.0f}s; "
              f"null share {np.isnan(scalars).mean(0).round(3).tolist()}", flush=True)
    gpu = torch.from_numpy(np.array(images)).to(DEVICE)

    for arch in ["resnet18", "densenet121", "efficientnet_b0"]:
        out = cfg.CACHE / f"start_{arch}.pt"
        if out.exists():
            continue
        start = time.time()
        torch.manual_seed(0)
        model = TaskModel(arch, len(cfg.PUBLIC_FINDINGS)).to(DEVICE, memory_format=torch.channels_last)
        fit(model, gpu, public, table[cfg.PUBLIC_FINDINGS].to_numpy()[public], epochs=5)
        torch.save(model.state_dict(), out)
        print(f"start weights {arch} in {time.time() - start:.0f}s", flush=True)

    for name, hidden in [("full", [])] + [(f"fold{k}", f) for k, f in enumerate(FOLDS)]:
        seen = [f for f in cfg.PUBLIC_FINDINGS if f not in hidden]
        labels = table[seen].to_numpy()[public]
        if hidden and not (cfg.CACHE / f"start_resnet18_{name}.pt").exists():
            torch.manual_seed(0)
            model = TaskModel("resnet18", len(seen)).to(DEVICE, memory_format=torch.channels_last)
            fit(model, gpu, public, labels, epochs=5)
            torch.save(model.state_dict(), cfg.CACHE / f"start_resnet18_{name}.pt")
        out = cfg.CACHE / f"evidence_{name}.npy"
        if out.exists():
            continue
        start = time.time()
        torch.manual_seed(0)
        net = DescriptorNet(TaskModel("resnet50_fine", 1), len(seen)).to(DEVICE, memory_format=torch.channels_last)
        train_descriptors(net, gpu, public, labels, to_input, augment)
        torch.save(net.state_dict(), cfg.CACHE / f"descriptor_{name}.pt")
        where = np.arange(len(table)) if name == "full" else public
        np.save(out, evidence_fields(net, gpu, packed, where, to_input))
        print(f"descriptors {name} in {time.time() - start:.0f}s", flush=True)
    print("PHASE0_NETWORKS_DONE", flush=True)


if __name__ == "__main__":
    main()
