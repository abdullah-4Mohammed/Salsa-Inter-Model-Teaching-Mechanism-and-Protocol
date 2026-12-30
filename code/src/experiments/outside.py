# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Scores at three outside hospitals: Indiana (USA), VinDr-CXR (Vietnam) and CheXpert Plus (Stanford, USA).

Senders are the NIH nodes. The receiving hospital has images and no labels; its labels only score the result.
Its images are split in two halves by patient or report, and each half is scored by a copy that learned on the
other half. VinDr-CXR labels are the agreement of five radiologists. Only summary numbers are written, and no
model trained on a restricted set is kept.
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from experiments import settings as cfg
from experiments.common import World
from experiments.dataset_samples import named
from experiments.dev_learning import load_start
from experiments.main_trained import chosen_way
from experiments.main_whole import chosen_share
from experiments.metrics import compare, full
from experiments.nets import DEVICE, TaskModel, fit, predict, to_input
from experiments.second_hospital import RAW as INDIANA
from experiments.second_hospital import load as load_indiana
from experiments.second_hospital import ranks
from salsa.anatomy import segment
from salsa.describe import DESCRIPTORS, DescriptorNet
from salsa.eyes import LOOKS, Basis, appearance, load_network
from salsa.hint import SIZE_BANDS, View, simple_model
from salsa.learn import soft_targets
from salsa.manifest import BASE_CHANNELS, BASE_SCALARS, base_fields, evidence_fields
from salsa.reader import match, match_whole

SETS = ["indiana", "vindr", "chexpert"]
PAIRS = [("salsa_full", o) for o in ("salsa_full_hint", "salsa_basic_hint", "fedavg", "model_transfer", "distil", "classifier")]


def load(name):
    """Small and large images, a person or report number per image, and labels (NaN is unknown)."""
    if name == "indiana":
        small, people, labels = load_indiana()
        path = cfg.CACHE / "indiana_512.npy"
        if not path.exists():
            shots = pd.read_csv(INDIANA / "indiana_projections.csv").query("projection == 'Frontal'")
            out = np.zeros((len(shots), 512, 512), np.uint8)
            for k, file in enumerate(shots["filename"]):
                with Image.open(INDIANA / "images" / "images_normalized" / file) as im:
                    out[k] = np.asarray(ImageOps.fit(im.convert("L"), (512, 512), Image.Resampling.BILINEAR))
            np.save(path, out)
        return small, np.load(path, mmap_mode="r"), people, labels
    here = cfg.ROOT / "raw" / name
    info = pd.read_csv(here / "sample.csv")
    if name == "vindr":
        table = pd.read_csv(here / "annotations" / "image_labels_test.csv").set_index("image_id").loc[info["image_id"]]
        labels = {f: named(table, f).astype(float) for f in cfg.TARGETS}
    else:
        labels = {f: named(info, f).astype(float) for f in cfg.TARGETS}
        labels = {f: np.where(v == -1, np.nan, np.nan_to_num(v, nan=0.0)) for f, v in labels.items()}
    return np.load(here / "sample_224.npy"), np.load(here / "sample_512.npy"), np.arange(len(info)), labels


def manifests(name, small, large):
    """All fields of the set's images. Kept next to the restricted images, never in the shared results."""
    path = (cfg.CACHE if name == "indiana" else cfg.ROOT / "raw" / name) / f"{name}_whole_fields.npz"
    if not path.exists():
        packed, unknown = segment(small), np.full(len(small), np.nan)
        scalars, cells = base_fields(small, packed, unknown, unknown, unknown)
        net = DescriptorNet(TaskModel("resnet50_fine", 1), len(DESCRIPTORS)).to(DEVICE)
        net.load_state_dict(torch.load(cfg.CACHE / "descriptor_full.pt"))
        evidence = evidence_fields(net.eval(), torch.from_numpy(np.array(small)).to(DEVICE), packed, np.arange(len(small)), to_input)
        peak = evidence.reshape(len(small), evidence.shape[1], -1).astype(np.float32).max(-1)
        looks = Basis.load(cfg.CACHE / "eyes_shared.pt")(appearance(load_network(cfg.CACHE / "torch" / "hub"), large, packed))
        np.savez(path, scalars=np.concatenate([scalars, peak], 1), cells=np.concatenate([cells, evidence], 1), looks=looks)
    saved = np.load(path)
    return saved["scalars"], saved["cells"], saved["looks"]


def main(seed):
    path = cfg.RUNS / f"outside_seed{seed}.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    _, way = chosen_way()
    style, share, names = way.pop("style"), chosen_share(), list(DESCRIPTORS.values())
    old, world = World(seed), None
    hints = {1: {n: old.make_hint(n)[0] for n in cfg.NODES}}
    readers = {1: old.reader}
    smooth = {1: old.ridge}
    del old
    torch.cuda.empty_cache()
    world = World(seed, whole=True)
    hints[2] = {n: json.loads((cfg.RUNS / f"hint_whole_{n}_seed{seed}.json").read_text()) for n in cfg.NODES}
    readers[2], smooth[2] = world.reader, world.ridge
    fed = load_start("resnet18", len(cfg.PUBLIC_FINDINGS))
    fed.new_head("own", len(cfg.TARGETS))
    fed.load_state_dict(torch.load(cfg.CACHE / f"fedavg_seed{seed}.pt"))
    public, heads, pupils, models = world.rows["public"], {}, {}, {}
    for n in cfg.NODES:
        view = world.view(n)
        count = len(world.rows[n])
        y = torch.as_tensor(world.labels(cfg.NODE_FINDING[n], world.rows[n])).to(DEVICE).float()
        heads[n] = simple_model(view.block("whole")[:count], y)[0]
        world.views.clear()
        models[n] = world.train_node(n)
        given = 1 / (1 + np.exp(-predict(models[n], world.images, public)[:, 0]))
        pupils[n] = load_start("resnet18", len(cfg.PUBLIC_FINDINGS))
        pupils[n].new_head("own")
        fit(pupils[n], world.images, public, given, seed=seed, **way)
    del view
    world.images = None
    torch.cuda.empty_cache()
    for name in SETS:
        if name in out:
            continue
        small, large, people, labels = load(name)
        scalars, cells, looks = manifests(name, small, large)
        gpu, every = torch.from_numpy(np.array(small)).to(DEVICE), np.arange(len(small))
        half = np.random.default_rng(seed).permutation(people.max() + 1)[people] % 2
        fed_scores, out[name] = predict(fed, gpu, every), {}
        for n in cfg.NODES:
            finding = cfg.NODE_FINDING[n]
            scores = {"fedavg": fed_scores[:, cfg.TARGETS.index(finding)], "model_transfer": predict(models[n], gpu, every)[:, 0],
                      "distil": predict(pupils[n], gpu, every)[:, 0]}
            scores |= {k: np.zeros(len(small)) for k in ("salsa_basic_hint", "salsa_full_hint", "salsa_full", "classifier")}
            for k in (0, 1):
                learn, check = np.flatnonzero(half != k), np.flatnonzero(half == k)
                order, count = np.concatenate([learn, check]), len(learn)
                view = View.of(scalars[order], cells[order], BASE_SCALARS + [f"peak_{d}" for d in names], BASE_CHANNELS + names,
                               ridge=smooth[2], reference=np.arange(count), looks=looks[order], look_names=LOOKS)
                m = match_whole(view, hints[2][n])
                chance = readers[2]({a: b[:count] for a, b in m.items()}, hints[2][n])
                hint_scores = ranks(readers[2]({a: b[count:] for a, b in m.items()}, hints[2][n]))
                scores["salsa_full_hint"][check] = hint_scores
                scores["classifier"][check] = ranks((view.block("whole")[count:] @ heads[n]).cpu().numpy())
                view.ridge = smooth[1]
                view.cache.clear()
                m = match(view, hints[1][n])
                scores["salsa_basic_hint"][check] = ranks(readers[1]({a: b[count:] for a, b in m.items()}, hints[1][n]))
                pupil = load_start("resnet18", len(cfg.PUBLIC_FINDINGS))
                pupil.new_head("own")
                t, w = soft_targets(chance, hints[2][n], style)
                fit(pupil, gpu, learn, t, w, seed=seed, **{**way, "epochs": 20})
                scores["salsa_full"][check] = share * ranks(predict(pupil, gpu, check)[:, 0]) + (1 - share) * hint_scores
            known = np.isfinite(labels[finding])
            y, scores = labels[finding][known], {k: v[known] for k, v in scores.items()}
            band = hints[2][n]["size_band"]
            rate = (SIZE_BANDS[band] + SIZE_BANDS[band + 1]) / 2
            out[name][finding] = {"positives": int(y.sum()), "images": len(y), "measures": {k: full(y, v, rate) for k, v in scores.items()},
                                  "intervals": compare(y, scores, people[known], PAIRS, times=300)}
            print(seed, name, finding, int(y.sum()), {k: round(v["auroc"], 3) for k, v in out[name][finding]["measures"].items()}, flush=True)
        path.write_text(json.dumps(out))
    print(f"OUTSIDE_DONE_{seed}", flush=True)


if __name__ == "__main__":
    for s in [int(a) for a in sys.argv[1:]] or cfg.SEEDS + cfg.SET1_SEEDS:
        main(s)
