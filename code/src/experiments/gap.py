# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Everything two hospitals can measure about a hint and about the gap between them.

The second hospital and the receiver may belong to different health systems. Their hints for the same finding then
differ more than hints of two hospitals that share one image source. The size of this gap is measured on findings
that both sides already know, so it does not have to be guessed. No decision is taken here: the numbers are kept,
and the rules in `salsa.confirm` read them.
"""
import numpy as np
import pandas as pd
import torch

from experiments import settings as cfg
from experiments.nets import DEVICE, TaskModel, to_input
from experiments.outside import load
from experiments.phase0_networks import FOLDS
from experiments.second_hospital import RAW as INDIANA
from salsa.anatomy import segment
from salsa.describe import DESCRIPTORS, DescriptorNet
from salsa.eyes import LOOKS
from salsa.hint import MIN_GROUP, View, build
from salsa.manifest import BASE_CHANNELS, BASE_SCALARS, evidence_fields
from salsa.reader import match_whole

MIN_CASES = 40  # cases of a finding a hospital needs to speak about it

# The public findings under the names the outside hospitals use. A finding that has no clear counterpart is left out.
NAMES = {
    "indiana": {"Atelectasis": ["Pulmonary Atelectasis"], "Consolidation": ["Consolidation"], "Edema": ["Pulmonary Edema"],
                "Emphysema": ["Emphysema", "Pulmonary Emphysema"], "Fibrosis": ["Pulmonary Fibrosis"], "Infiltration": ["Infiltrate"],
                "Mass": ["Mass"], "Nodule": ["Nodule"], "Pneumonia": ["Pneumonia"]},
    "vindr": {"Atelectasis": "Atelectasis", "Consolidation": "Consolidation", "Fibrosis": "Pulmonary fibrosis",
              "Infiltration": "Infiltration", "Nodule": "Nodule/Mass", "Pleural_Thickening": "Pleural thickening", "Pneumonia": "Pneumonia"},
    "chexpert": {"Atelectasis": "Atelectasis", "Consolidation": "Consolidation", "Edema": "Edema", "Pneumonia": "Pneumonia"},
}


def public_labels(name):
    """Labels of an outside hospital for the public findings it has enough cases of. NaN is unknown."""
    here, names = cfg.ROOT / "raw" / name, NAMES[name]
    if name == "indiana":
        shots = pd.read_csv(INDIANA / "indiana_projections.csv").query("projection == 'Frontal'")
        problems = pd.read_csv(INDIANA / "indiana_reports.csv").set_index("uid")["Problems"].fillna("")
        coded = [set(problems[u].split(";")) for u in shots["uid"]]
        out = {f: np.array([float(bool(c & set(p))) for c in coded]) for f, p in names.items()}
    else:
        table = pd.read_csv(here / "sample.csv")
        if name == "vindr":
            table = pd.read_csv(here / "annotations" / "image_labels_test.csv").set_index("image_id").loc[table["image_id"]]
        out = {f: table[p].to_numpy(float) for f, p in names.items()}
        out = {f: np.where(v == -1, np.nan, np.nan_to_num(v, nan=0.0)) for f, v in out.items()}
    return {f: v for f, v in out.items() if np.nansum(v) >= MIN_CASES}


def saved_fields(name):
    return np.load((cfg.CACHE if name == "indiana" else cfg.ROOT / "raw" / name) / f"{name}_whole_fields.npz")


def fold_view(name, fold, ridge):
    """The hospital's images as seen by the practice networks that never saw the findings of this fold."""
    path = (cfg.CACHE if name == "indiana" else cfg.ROOT / "raw" / name) / f"{name}_evidence_fold{fold}.npy"
    seen, saved = [f for f in cfg.PUBLIC_FINDINGS if f not in FOLDS[fold]], saved_fields(name)
    if not path.exists():
        small = np.array(load(name)[0])
        net = DescriptorNet(TaskModel("resnet50_fine", 1), len(seen)).to(DEVICE)
        net.load_state_dict(torch.load(cfg.CACHE / f"descriptor_fold{fold}.pt"))
        np.save(path, evidence_fields(net.eval(), torch.from_numpy(small).to(DEVICE), segment(small), np.arange(len(small)), to_input))
    evidence, names = np.load(path), [DESCRIPTORS[f] for f in seen]
    peak = evidence.reshape(len(evidence), len(seen), -1).astype(np.float32).max(-1)
    return View.of(np.concatenate([saved["scalars"][:, :len(BASE_SCALARS)], peak], 1),
                   np.concatenate([saved["cells"][:, :len(BASE_CHANNELS)], evidence], 1),
                   BASE_SCALARS + [f"peak_{n}" for n in names], BASE_CHANNELS + names, ridge=ridge, looks=saved["looks"], look_names=LOOKS)


PARTS = ["expected_effect", "evidence", "looks", "whole", "opinion"]


def read(view, hint):
    """How well each image fits each part of a hint: (parts, images)."""
    scores = match_whole(view, hint)
    return np.stack([scores[p].float().cpu().numpy() for p in PARTS]).astype(np.float32)


def prepare(second, labels, node="c", parts=4, seed=0):
    """What a second hospital works out once for each finding it knows: its own hint, what hints of its own find on
    records they were not made from, and two hints from separate halves of its records."""
    own = {}
    for f, y in labels.items():
        y = np.asarray(y, float)
        sure, order = np.isfinite(y), np.random.default_rng(seed).permutation(len(y))
        if min(((y == 1) & (order % 2 == k)).sum() for k in (0, 1)) < MIN_GROUP:
            continue  # too few cases to see how well its hint repeats itself
        make = lambda rows: build(second, np.nan_to_num(y), f, node, label=f, rows=np.flatnonzero(rows & sure))  # noqa: E731
        apart = np.zeros((len(PARTS), len(y)), np.float32)
        for k in range(parts):
            kept = order % parts == k
            apart[:, kept] = read(second, make(~kept))[:, kept]
        own[f] = {"y": y, "part": order % parts, "apart": apart, "hint": make(sure),
                  "halves": np.stack([read(second, make(order % 2 == k)) for k in (0, 1)])}
    return own
