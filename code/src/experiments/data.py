# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Loads the images and labels, and splits patients between the public set, the nodes and the test set."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from experiments import settings as cfg


def load_table():
    """One row per image: patient, age, sex, view and one 0/1 column per finding."""
    raw = pd.read_csv(cfg.RAW / "Data_Entry_2017.csv")
    table = pd.DataFrame({
        "image": raw["Image Index"],
        "patient": raw["Patient ID"].astype(int),
        "age": raw["Patient Age"].astype(str).str.extract(r"(\d+)")[0].astype(float),
        "male": (raw["Patient Gender"] == "M").astype(float),
        "ap_view": (raw["View Position"] == "AP").astype(float),
    })
    table.loc[(table["age"] > 100) | (table["age"] <= 0), "age"] = np.nan
    names = raw["Finding Labels"].str.split("|").apply(set)
    for finding in cfg.FINDINGS:
        table[finding] = names.apply(lambda s, f=finding: float(f in s))
    return table


def load_images(table):
    """All images as one uint8 array (n, 224, 224), cached on disk."""
    path = cfg.CACHE / "images.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    out = np.lib.format.open_memmap(path.with_suffix(".tmp.npy"), "w+", np.uint8, (len(table), 224, 224))

    def read(item):
        row, name = item
        with Image.open(cfg.RAW / "images-224" / "images-224" / name) as im:
            out[row] = np.asarray(im.convert("L"))

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(read, enumerate(table["image"]), chunksize=64))
    out.flush()
    path.with_suffix(".tmp.npy").rename(path)
    return np.load(path, mmap_mode="r")


def split(table, seed):
    """Row numbers for each part. The public part is the same for every seed.

    Blank and duplicate images found by dataset_check are left out of the nodes and the test set.
    """
    patients = np.sort(table["patient"].unique())
    order = np.random.default_rng(cfg.PUBLIC_SEED).permutation(patients)
    n_public = int(cfg.PUBLIC_SHARE * len(order))
    public, private = order[:n_public], order[n_public:]
    private = np.random.default_rng(seed).permutation(private)
    n_node = int(cfg.NODE_SHARE * len(patients))
    groups = {"public_all": public}
    for k, node in enumerate(cfg.NODES):
        groups[node] = private[k * n_node:(k + 1) * n_node]
    groups["test"] = private[len(cfg.NODES) * n_node:]
    rows = {name: np.flatnonzero(table["patient"].isin(ids).to_numpy()) for name, ids in groups.items()}
    path = cfg.CACHE / "unfit.npy"
    unfit = np.load(path) if path.exists() else []
    rows = {k: v if k == "public_all" else v[~np.isin(v, unfit)] for k, v in rows.items()}
    has_target = table[cfg.TARGETS].to_numpy().max(1) > 0
    rows["public"] = rows["public_all"][~has_target[rows["public_all"]]]
    return rows


def holdout(table, rows, share, seed):
    """Splits rows into (rest, held out) without sharing a patient."""
    patients = table["patient"].to_numpy()[rows]
    unique = np.unique(patients)
    held = np.random.default_rng(seed).permutation(unique)[:int(share * len(unique))]
    mask = np.isin(patients, held)
    return rows[~mask], rows[mask]
