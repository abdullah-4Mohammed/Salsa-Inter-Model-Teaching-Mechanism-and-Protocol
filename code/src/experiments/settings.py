# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Fixed settings shared by every experiment."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("SALSA_ROOT", "/opt/dlami/nvme/salsa"))
RAW = ROOT / "raw" / "nih" / "x"
CACHE = Path(os.environ.get("SALSA_CACHE", ROOT / "cache"))
RUNS = Path(os.environ.get("SALSA_RUNS", ROOT / "runs"))

TARGETS = ["Cardiomegaly", "Effusion", "Pneumothorax"]
PUBLIC_FINDINGS = [
    "Atelectasis", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Hernia",
    "Infiltration", "Mass", "Nodule", "Pleural_Thickening", "Pneumonia",
]
FINDINGS = TARGETS + PUBLIC_FINDINGS

NODES = ["A", "B", "C"]
NODE_FINDING = dict(zip(NODES, TARGETS))
NODE_ARCH = {"A": "resnet18", "B": "densenet121", "C": "efficientnet_b0"}

PUBLIC_SHARE = 0.25
NODE_SHARE = 0.20
PUBLIC_SEED = 1000
SEEDS = [0, 1, 2]
SET1_SEEDS = [3, 4, 5]  # first set of splits; each set is first used after the choices for it were fixed
SET2_SEEDS = [6, 7, 8]  # second set
SET3_SEEDS = [9, 10, 11]  # third set
SET4_SEEDS = [12, 13, 14]  # fourth set
