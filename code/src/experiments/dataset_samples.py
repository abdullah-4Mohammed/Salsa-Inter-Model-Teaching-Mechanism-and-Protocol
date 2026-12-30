# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Compares small samples of four datasets on what a hint can describe.

For each sample: how much of a manifest can be filled in, how well hints made by the NIH nodes work there, and,
where radiologists drew boxes, whether the hint points at the right part of the chest. The image work is the
same for every set. Only summary numbers are written, never a single case.
"""
import json

import numpy as np
import pandas as pd
import torch

from experiments import settings as cfg
from experiments.common import World
from experiments.data import load_images, load_table, split
from experiments.metrics import auroc
from experiments.nets import DEVICE, TaskModel, predict, to_input
from experiments.second_hospital import load as load_indiana
from salsa.anatomy import STRUCTURES, segment, unpack
from salsa.describe import DESCRIPTORS, DescriptorNet
from salsa.hint import View
from salsa.manifest import BASE_CHANNELS, BASE_SCALARS, GRID, _warp, base_fields, evidence_fields, lung_frame
from salsa.reader import match

RAW = cfg.ROOT / "raw"
SAME_NAME = {"Effusion": ["Pleural effusion", "Pleural Effusion"]}
ABOUT = {
    "NIH ChestX-ray14": {"labels from": "report text, by software", "terms": "open", "original size": "1024 x 1024"},
    "Indiana University": {"labels from": "report coding, by people", "terms": "non-commercial", "original size": "about 2048 wide"},
    "VinDr-CXR": {"labels from": "agreement of five radiologists, with boxes", "terms": "signed agreement, research only"},
    "CheXpert Plus": {"labels from": "report text, by software", "terms": "account approval, research only"},
}


def sample(positive, patients, targets=400, others=600):
    """Rows of one image per patient: up to `targets` with a target finding and `others` without."""
    order = np.random.default_rng(0).permutation(len(patients))
    order = order[np.unique(patients[order], return_index=True)[1]]
    order = np.random.default_rng(1).permutation(order)
    return np.concatenate([order[positive[order]][:targets], order[~positive[order]][:others]])


def named(frame, finding):
    return next((frame[n].to_numpy() for n in [finding, *SAME_NAME.get(finding, [])] if n in frame), None)


def sets():
    """Yields name, images, labels by finding (NaN is unknown) and boxes as (row, finding, x0, y0, x1, y1) shares."""
    table = load_table()
    rows = split(table, 0)["public_all"]  # patients that belong to no node and no test set
    pick = rows[sample(table[cfg.TARGETS].to_numpy()[rows].max(1) > 0, table["patient"].to_numpy()[rows])]
    images = load_images(table)
    boxes = pd.read_csv(cfg.RAW / "BBox_List_2017_Official_NIH.csv")
    boxes = boxes[boxes["Finding Label"].isin(cfg.TARGETS)]
    where = {n: k for k, n in enumerate(table["image"])}
    boxed = np.array([where[n] for n in boxes["Image Index"]])
    unique, inverse = np.unique(boxed, return_inverse=True)
    numbers = boxes.iloc[:, 2:6].to_numpy(float)
    marks = [(int(len(pick) + inverse[k]), boxes["Finding Label"].iloc[k], x / 1024, y / 1024, (x + w) / 1024, (y + h) / 1024)
             for k, (x, y, w, h) in enumerate(numbers)]
    yield ("NIH ChestX-ray14", np.concatenate([images[np.sort(pick)], images[unique]]),
           {f: table[f].to_numpy()[np.sort(pick)] for f in cfg.TARGETS}, marks, len(pick))

    images, reports, labels = load_indiana()
    pick = sample(np.stack(list(labels.values())).max(0) > 0, reports)
    yield "Indiana University", images[pick], {f: v[pick] for f, v in labels.items()}, [], len(pick)

    info = pd.read_csv(RAW / "vindr" / "sample.csv").set_index("image_id")
    labels = pd.read_csv(RAW / "vindr" / "annotations" / "image_labels_test.csv").set_index("image_id").loc[info.index]
    boxes = pd.read_csv(RAW / "vindr" / "annotations" / "annotations_test.csv").dropna(subset=["x_min"])
    boxes = boxes[boxes["image_id"].isin(info.index)]
    marks = []
    for f in cfg.TARGETS:
        for b in boxes[boxes["class_name"].isin([f, *SAME_NAME.get(f, [])])].itertuples():
            row = info.index.get_loc(b.image_id)
            h, w = info["height"].iloc[row], info["width"].iloc[row]
            marks.append((row, f, b.x_min / w, b.y_min / h, b.x_max / w, b.y_max / h))
    yield "VinDr-CXR", np.load(RAW / "vindr" / "sample_224.npy"), {f: named(labels, f).astype(float) for f in cfg.TARGETS}, marks, len(info)

    if (RAW / "chexpert" / "sample.csv").exists():
        info = pd.read_csv(RAW / "chexpert" / "sample.csv")
        labels = {f: named(info, f).astype(float) for f in cfg.TARGETS}
        labels = {f: np.where(v == -1, np.nan, np.nan_to_num(v, nan=0.0)) for f, v in labels.items()}  # -1 is "uncertain"
        yield "CheXpert Plus", np.load(RAW / "chexpert" / "sample_224.npy"), labels, [], len(info)


def pointing(marks, theta, lungs, finding, hint):
    """Do the hint's strongest places lie where radiologists drew their boxes?"""
    mine = [m for m in marks if m[1] == finding]
    if len(mine) < 10:
        return None
    rows = sorted({m[0] for m in mine})
    size = 224
    drawn = torch.zeros(len(rows), 1, size, size, device=DEVICE)
    for r, _, x0, y0, x1, y1 in mine:
        drawn[rows.index(r), 0, int(y0 * size):int(np.ceil(y1 * size)), int(x0 * size):int(np.ceil(x1 * size))] = 1
    inside = _warp(drawn, theta[rows], 4 * size)
    area = (theta[rows][:, 0, 0] * theta[rows][:, 1, 1])
    kept = inside.mean((1, 2, 3)) * area / drawn.mean((1, 2, 3)).clamp(min=1e-6)
    on_lung = (drawn[:, 0] * lungs[rows]).sum((1, 2)) / drawn[:, 0].sum((1, 2)).clamp(min=1)
    average = torch.nn.functional.adaptive_avg_pool2d(inside, GRID).mean(0)[0].flatten().cpu().numpy()
    region = np.array(hint["localisation"])
    return {"images with boxes": len(rows), "share of the box inside the frame": float(kept.clamp(max=1).mean()),
            "share of the box on visible lung": float(on_lung.mean()),
            "box cover in the hint's strongest places": float(average[region == 3].mean()),
            "box cover elsewhere": float(average[region < 3].mean()),
            "average box map": average.round(3).tolist()}


def main():
    world = World(0)
    hints = {cfg.NODE_FINDING[n]: world.make_hint(n)[0] for n in cfg.NODES}
    models = {cfg.NODE_FINDING[n]: world.train_node(n) for n in cfg.NODES}
    net = DescriptorNet(TaskModel("resnet50_fine", 1), len(DESCRIPTORS)).to(DEVICE)
    net.load_state_dict(torch.load(cfg.CACHE / "descriptor_full.pt"))
    net.eval()
    names, out = list(DESCRIPTORS.values()), {}
    for name, images, labels, marks, count in sets():
        unknown = np.full(len(images), np.nan)  # age, sex and view are left out everywhere, so that sets compare fairly
        packed = segment(images)
        scalars, cells = base_fields(images, packed, unknown, unknown, unknown)
        gpu = torch.from_numpy(np.array(images)).to(DEVICE)
        evidence = evidence_fields(net, gpu, packed, np.arange(len(images)), to_input)
        peak = evidence.reshape(len(images), len(names), -1).astype(np.float32).max(-1)
        view = View.of(np.concatenate([scalars, peak], 1)[:count], np.concatenate([cells, evidence], 1)[:count],
                       BASE_SCALARS + [f"peak_{n}" for n in names], BASE_CHANNELS + names, ridge=world.ridge)
        masks = torch.from_numpy(unpack(packed)).to(DEVICE)
        theta = lung_frame(masks)
        lungs = (masks[:, STRUCTURES.index("left_lung")] | masks[:, STRUCTURES.index("right_lung")]).float()
        lungs = torch.nn.functional.interpolate(lungs[:, None], size=224)[:, 0]
        row = {**ABOUT[name], "images": count,
               "measurements filled in": float(np.isfinite(scalars[:count, :-3]).mean()),
               "lungs found": float((theta[:count, 0, 0] < 1.05).float().mean()), "findings": {}}
        ratio = scalars[:count, 0]
        for f, y in labels.items():
            known = np.isfinite(y)
            m = match(view, hints[f])
            hint_score = world.reader(m, hints[f])
            row["findings"][f] = {
                "cases": int(np.nansum(y)), "uncertain": int((~known).sum()),
                "hint from NIH, AUROC": auroc(y[known], hint_score[known]) if np.nansum(y) >= 5 else None,
                "model from NIH, AUROC": auroc(y[known], predict(models[f], gpu, np.arange(count))[:, 0][known]) if np.nansum(y) >= 5 else None,
                "boxes": pointing(marks, theta, lungs, f, hints[f])}
        y = labels["Cardiomegaly"]
        ok = np.isfinite(ratio) & np.isfinite(y)
        row["heart size alone finds the enlarged heart, AUROC"] = auroc(y[ok], ratio[ok])
        out[name] = row
        print(name, json.dumps({k: v for k, v in row.items() if k != "findings"}), flush=True)
        for f, v in row["findings"].items():
            print("  ", f, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items() if k != "boxes"},
                  {k: round(x, 3) for k, x in (v["boxes"] or {}).items() if k != "average box map"}, flush=True)
    (cfg.RUNS / "dataset_samples.json").write_text(json.dumps(out, indent=1))
    print("DATASET_SAMPLES_DONE", flush=True)


if __name__ == "__main__":
    main()
