# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Loads a receiver's saved model by itself and scores it. No hint, sender or Salsa module is loaded."""
import json
import sys

import numpy as np
import torch

from experiments import settings as cfg
from experiments.data import load_images, load_table, split
from experiments.metrics import auroc
from experiments.nets import DEVICE, TaskModel, predict


def main(path, seed, finding):
    table = load_table()
    rows = split(table, int(seed))["test"]
    images = torch.from_numpy(np.array(load_images(table)[rows])).to(DEVICE)
    model = TaskModel("resnet18", 1).to(DEVICE, memory_format=torch.channels_last)
    model.add_part("new")
    model.load_state_dict(torch.load(path))
    score = predict(model, images, np.arange(len(rows)), "new")[:, 0]
    loaded = [m for m in sys.modules if m.startswith("salsa")]
    print(json.dumps({"auroc": auroc(table[finding].to_numpy()[rows], score), "salsa modules loaded": loaded,
                      "public findings": len(cfg.PUBLIC_FINDINGS)}))


if __name__ == "__main__":
    main(*sys.argv[1:])
