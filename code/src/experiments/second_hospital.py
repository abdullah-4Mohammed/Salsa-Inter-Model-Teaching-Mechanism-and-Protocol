# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""The receiver is a real second hospital with its own equipment and patients.

Senders are nodes A and B of the main run (NIH, Maryland). The receiver is the Indiana University chest
X-ray collection, which has no labels at training time. Its images are split in two halves by report;
each half is scored by models that learned on the other half.
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from experiments import settings as cfg
from experiments.common import RECIPE, World
from experiments.dev_learning import load_start
from experiments.main_exchange import scrambled
from experiments.main_trained import chosen_way
from experiments.metrics import compare, full
from experiments.nets import DEVICE, TaskModel, fit, predict, to_input
from salsa.anatomy import segment
from salsa.describe import DESCRIPTORS, DescriptorNet
from salsa.hint import SIZE_BANDS, View
from salsa.learn import soft_targets
from salsa.manifest import BASE_CHANNELS, BASE_SCALARS, base_fields, evidence_fields
from salsa.reader import match

RAW = cfg.ROOT / "raw" / "indiana" / "x"
PROBLEM = {"Cardiomegaly": "Cardiomegaly", "Effusion": "Pleural Effusion", "Pneumothorax": "Pneumothorax"}


def load():
    """Frontal images as squares of 224 pixels, report numbers and labels from the reports' coded problems."""
    shots = pd.read_csv(RAW / "indiana_projections.csv").query("projection == 'Frontal'")
    problems = pd.read_csv(RAW / "indiana_reports.csv").set_index("uid")["Problems"].fillna("")
    path = cfg.CACHE / "indiana_images.npy"
    if not path.exists():
        out = np.zeros((len(shots), 224, 224), np.uint8)
        for k, name in enumerate(shots["filename"]):
            with Image.open(RAW / "images" / "images_normalized" / name) as im:
                out[k] = np.asarray(ImageOps.fit(im.convert("L"), (224, 224), Image.BILINEAR))
        np.save(path, out)
    coded = [set(problems[u].split(";")) for u in shots["uid"]]
    labels = {f: np.array([float(p in c) for c in coded]) for f, p in PROBLEM.items()}
    return np.load(path), shots["uid"].to_numpy(), labels


def manifests(images):
    path = cfg.CACHE / "indiana_fields.npz"
    if path.exists():
        saved = np.load(path)
        return saved["scalars"], saved["cells"]
    packed = segment(images)
    unknown = np.full(len(images), np.nan)
    scalars, cells = base_fields(images, packed, unknown, unknown, unknown)
    net = DescriptorNet(TaskModel("resnet50_fine", 1), len(DESCRIPTORS)).to(DEVICE)
    net.load_state_dict(torch.load(cfg.CACHE / "descriptor_full.pt"))
    evidence = evidence_fields(net.eval(), torch.from_numpy(images).to(DEVICE), packed, np.arange(len(images)), to_input)
    peak = evidence.reshape(len(images), evidence.shape[1], -1).astype(np.float32).max(-1)
    scalars, cells = np.concatenate([scalars, peak], 1), np.concatenate([cells, evidence], 1)
    np.savez(path, scalars=scalars, cells=cells)
    return scalars, cells


def ranks(v):
    return (np.argsort(np.argsort(v)) + 0.5) / len(v)


def main(seed, trained=False):
    """trained: every method that learns does so in a separate copy of the whole network, as in main_trained."""
    way = chosen_way()[1] if trained else RECIPE
    style, epochs = way["style"], way["epochs"] if trained else 5
    images, reports, labels = load()
    scalars, cells = manifests(images)
    names = list(DESCRIPTORS.values())
    gpu = torch.from_numpy(images).to(DEVICE)
    world = World(seed)
    fold = np.random.default_rng(seed).permutation(reports.max() + 1)[reports] % 2
    fed = load_start("resnet18", len(cfg.PUBLIC_FINDINGS))
    fed.new_head("own", len(cfg.TARGETS))
    fed.load_state_dict(torch.load(cfg.CACHE / f"fedavg_seed{seed}.pt"))
    fed_scores = predict(fed, gpu, np.arange(len(images)))
    out = {}
    for sender in ("A", "B", "C"):
        finding = cfg.NODE_FINDING[sender]
        y = labels[finding]
        hint, _ = world.make_hint(sender)
        model = world.train_node(sender)
        scores = {"fedavg": fed_scores[:, cfg.TARGETS.index(finding)],
                  "model_transfer": predict(model, gpu, np.arange(len(images)))[:, 0]}
        public = world.rows["public"]
        given = 1 / (1 + np.exp(-predict(model, world.images, public)[:, 0]))
        pupil = load_start("resnet18", len(cfg.PUBLIC_FINDINGS))
        pupil.add_part("new")
        fit(pupil, world.images, public, given, tag="new", epochs=epochs, train_trunk=trained, seed=seed)
        scores["distil"] = predict(pupil, gpu, np.arange(len(images)), "new")[:, 0]
        for name in ("salsa_hint", "salsa", "scrambled", "own_labels"):
            scores[name] = np.zeros(len(images))
        for k in (0, 1):
            learn, check = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            order = np.concatenate([learn, check])
            view = View.of(scalars[order], cells[order], BASE_SCALARS + [f"peak_{n}" for n in names],
                           BASE_CHANNELS + names, ridge=world.ridge, reference=np.arange(len(learn)))
            for name, h in (("salsa", hint), ("scrambled", scrambled(hint, seed))):
                m = match(view, h)
                chance = world.reader({a: b[:len(learn)] for a, b in m.items()}, h)
                if name == "salsa":
                    test = world.reader({a: b[len(learn):] for a, b in m.items()}, h)
                    scores["salsa_hint"][check] = ranks(test)
                t, w = soft_targets(chance, h, style)
                pupil = load_start("resnet18", len(cfg.PUBLIC_FINDINGS))
                pupil.add_part("new")
                fit(pupil, gpu, learn, t, w, "new", epochs=20, train_trunk=trained, seed=seed)
                scores[name][check] = ranks(predict(pupil, gpu, check, "new")[:, 0])
            if y[learn].sum() >= 10:
                pupil = load_start("resnet18", len(cfg.PUBLIC_FINDINGS))
                pupil.add_part("new")
                fit(pupil, gpu, learn, y[learn], tag="new", epochs=20, train_trunk=trained, seed=seed)
                scores["own_labels"][check] = ranks(predict(pupil, gpu, check, "new")[:, 0])
        if trained:
            scores["salsa_trained"] = ranks(scores["salsa"]) + ranks(scores["salsa_hint"])
        band = hint["size_band"]
        rate = (SIZE_BANDS[band] + SIZE_BANDS[band + 1]) / 2
        main_name = "salsa_trained" if trained else "salsa"
        out[finding] = {"positives": int(y.sum()), "images": len(y),
                        "intervals": compare(y, scores, reports, [
                            (main_name, o) for o in ("scrambled", "salsa_hint", "fedavg", "distil", "model_transfer")]),
                        "measures": {k: full(y, v, rate) for k, v in scores.items()}}
        print(finding, int(y.sum()), {k: round(v["auroc"], 3) for k, v in out[finding]["measures"].items()}, flush=True)
    (cfg.RUNS / f"second_{'trained' if trained else 'hospital'}_seed{seed}.json").write_text(json.dumps(out))
    print(f"SECOND_HOSPITAL_DONE_{seed} {'trained' if trained else ''}", flush=True)


if __name__ == "__main__":
    for s in [int(a) for a in sys.argv[1:] if a.isdigit()] or cfg.SEEDS:
        main(s, "trained" in sys.argv)
