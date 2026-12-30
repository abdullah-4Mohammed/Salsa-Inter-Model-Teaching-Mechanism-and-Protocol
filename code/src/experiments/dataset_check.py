# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Checks that each dataset fits the experiment before it is used.

Looks at image quality, duplicates, patient overlap, case counts, how often the anatomy is found, and
whether the enlarged-heart label agrees with the measured heart size. Labels in both sets come from
written reports. An independent radiologist reading is not part of this check.
"""
import hashlib
import json

import numpy as np

from experiments import settings as cfg
from experiments.data import load_images, load_table, split
from experiments.second_hospital import load, manifests
from salsa.manifest import BASE_SCALARS


def image_quality(images):
    flat = np.asarray(images).reshape(len(images), -1)
    spread, mean = [], []
    prints = {}
    for k, row in enumerate(flat):
        spread.append(row.std())
        mean.append(row.mean())
        prints.setdefault(hashlib.md5(row.tobytes()).hexdigest(), []).append(k)
    twins = [v for v in prints.values() if len(v) > 1]
    return {"images": len(images), "nearly blank": int((np.array(spread) < 10).sum()),
            "exact duplicates": int(sum(len(v) - 1 for v in twins)), "mean brightness": round(float(np.mean(mean)), 1),
            "mean spread": round(float(np.mean(spread)), 1)}, twins, set(np.flatnonzero(np.array(spread) < 10).tolist())


def main():
    out = {}
    table = load_table()
    quality, twins, unfit = image_quality(load_images(table))
    np.save(cfg.CACHE / "unfit.npy", np.array(sorted(unfit | {k for v in twins for k in v[1:]})))
    patient = table["patient"].to_numpy()
    quality["duplicates across different patients"] = int(sum(len(set(patient[v])) > 1 for v in twins))
    scalars = np.load(cfg.CACHE / "base_scalars.npy", mmap_mode="r")
    quality["heart and lungs measured"] = round(float(np.isfinite(scalars[:, 0]).mean()), 4)
    parts = {}
    for seed in cfg.SEEDS:
        rows = split(table, seed)
        sets = {k: set(patient[v]) for k, v in rows.items() if k != "public"}
        names = list(sets)
        parts[seed] = {"patients shared between parts": sum(len(sets[a] & sets[b]) for i, a in enumerate(names) for b in names[i + 1:]),
                       "target cases left in public part": int(table.iloc[rows["public"]][cfg.TARGETS].to_numpy().sum())}
    quality["splits"] = parts
    quality["bedside (AP) share"] = {f: round(float(table.loc[table[f] == 1, "ap_view"].mean()), 3) for f in cfg.TARGETS}
    quality["bedside (AP) share, all"] = round(float(table["ap_view"].mean()), 3)
    ratio, big = scalars[:, 0], table["Cardiomegaly"].to_numpy() == 1
    quality["heart-to-chest ratio"] = {"cardiomegaly": round(float(np.nanmean(ratio[big])), 3),
                                       "others": round(float(np.nanmean(ratio[~big])), 3)}
    out["NIH ChestX-ray14"] = quality
    print(json.dumps(quality, indent=1), flush=True)

    images, reports, labels = load()
    quality, _, _ = image_quality(images)
    fields, _ = manifests(images)
    quality["reports"] = int(len(np.unique(reports)))
    quality["cases"] = {f: int(v.sum()) for f, v in labels.items()}
    quality["heart and lungs measured"] = round(float(np.isfinite(fields[:, 0]).mean()), 4)
    shared = [n for n in BASE_SCALARS if n not in ("age", "male", "ap_view")]
    index = [BASE_SCALARS.index(n) for n in shared]
    a, b = np.asarray(scalars[:, index]), fields[:, index]
    shift = (np.nanmean(b, 0) - np.nanmean(a, 0)) / np.nanstd(a, 0)
    order = np.argsort(-np.abs(shift))[:6]
    quality["largest differences from NIH, in standard deviations"] = {shared[k]: round(float(shift[k]), 2) for k in order}
    ratio = fields[:, 0]
    quality["heart-to-chest ratio"] = {"cardiomegaly": round(float(np.nanmean(ratio[labels["Cardiomegaly"] == 1])), 3),
                                       "others": round(float(np.nanmean(ratio[labels["Cardiomegaly"] == 0])), 3)}
    out["Indiana University"] = quality
    print(json.dumps(quality, indent=1), flush=True)
    (cfg.RUNS / "dataset_check.json").write_text(json.dumps(out, indent=1))
    print("DATASET_CHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
