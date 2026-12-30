# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Trains the evidence network for further rounds on the public images and scores every round.

usage: rounds train 2        one more round of 6 passes, then the reader is taught again and scored on public findings
       rounds test 1 5       the stored hint of these rounds on the unused splits

Round 1 is the network of the main runs. Every further round lives in its own cache folder, where links point to
all files that do not depend on the network, so the files of round 1 stay as they are.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

from experiments import settings as cfg
from experiments.phase0_networks import FOLDS

PASSES = 6
OWN = ("descriptor_", "evidence_", "reader", "checker", "confirmer", "public_patterns", "round")


def folders(number):
    if number == 1:
        return cfg.CACHE, cfg.RUNS
    cache, runs = cfg.CACHE / f"round{number}", cfg.RUNS / f"round{number}"
    cache.mkdir(exist_ok=True)
    runs.mkdir(exist_ok=True)
    for f in cfg.CACHE.iterdir():
        if f.is_file() and not f.name.startswith(OWN) and not (cache / f.name).exists():
            (cache / f.name).symlink_to(f)
    for name in ("dev_learning.json", "dev_trained.json"):  # the way of learning, chosen on public findings
        if not (runs / name).exists():
            (runs / name).symlink_to(cfg.RUNS / name)
    return cache, runs


def call(number, *job):
    """Runs a job on the files of one round."""
    cache, runs = folders(number)
    env = {**os.environ, "SALSA_CACHE": str(cache), "SALSA_RUNS": str(runs)}
    subprocess.run([sys.executable, "-m", *job], env=env, check=True)


def train(number):
    from experiments.data import load_images, load_table, split
    from experiments.nets import DEVICE, TaskModel, augment, to_input
    from salsa.describe import DescriptorNet, train_descriptors
    from salsa.manifest import evidence_fields
    before, (cache, _) = folders(number - 1)[0], folders(number)
    table = load_table()
    public = split(table, 0)["public"]
    packed = np.load(cfg.CACHE / "anatomy.npy", mmap_mode="r")
    images = torch.from_numpy(np.array(load_images(table))).to(DEVICE)
    times = {}
    for name, hidden in [("full", [])] + [(f"fold{k}", f) for k, f in enumerate(FOLDS)]:
        if (cache / f"evidence_{name}.npy").exists():
            continue
        seen = [f for f in cfg.PUBLIC_FINDINGS if f not in hidden]
        net = DescriptorNet(TaskModel("resnet50_fine", 1), len(seen)).to(DEVICE, memory_format=torch.channels_last)
        net.load_state_dict(torch.load(before / f"descriptor_{name}.pt"))
        start = time.time()
        train_descriptors(net, images, public, table[seen].to_numpy()[public], to_input, augment, epochs=PASSES, seed=number)
        times[name] = time.time() - start
        torch.save(net.state_dict(), cache / f"descriptor_{name}.pt")
        np.save(cache / f"evidence_{name}.npy",
                evidence_fields(net, images, packed, np.arange(len(table)) if name == "full" else public, to_input))
        print(f"round {number} {name}: trained in {times[name]:.0f}s", flush=True)
    return times


def practice(number):
    """AUROC of the reader on every public finding, taught without that finding."""
    rows = json.loads((folders(number)[1] / "phase0_whole.json").read_text())["by label and opinion"]
    by = {}
    for r in rows:
        by.setdefault(r["finding"], []).append(r["auroc"])
    return {f: float(np.mean(v)) for f, v in by.items()}


def test(number):
    """Stored hint alone, three hospitals in every order, on the unused splits."""
    from experiments.common import World, transfers
    from experiments.metrics import full
    from salsa.hint import SIZE_BANDS
    out = []
    for seed in cfg.SET2_SEEDS:
        world = World(seed, whole=True)
        for s, r, finding in transfers():
            hint = world.make_hint(s, finding)[0]
            rate = (SIZE_BANDS[hint["size_band"]] + SIZE_BANDS[hint["size_band"] + 1]) / 2
            out.append({"seed": seed, "sender": s, "receiver": r, "finding": finding,
                        **full(world.labels(finding, world.rows["test"]), world.read(r, hint)[1], rate)})
        del world
        torch.cuda.empty_cache()
    (cfg.RUNS / "round_test.json").write_text(json.dumps(out, default=float))
    print("round", number, {f: round(float(np.mean([o["auroc"] for o in out if o["finding"] == f])), 4) for f in cfg.TARGETS},
          "average", round(float(np.mean([o["auroc"] for o in out])), 4), flush=True)


def main():
    what, numbers = sys.argv[1], [int(a) for a in sys.argv[2:]]
    path = cfg.RUNS / "rounds.json"
    for number in numbers:
        if what == "train":
            times = train(number)
            torch.cuda.empty_cache()
            call(number, "experiments.phase0_whole")
            out = json.loads(path.read_text()) if path.exists() else {}
            for k in {1, number}:
                scores = practice(k)
                out[str(k)] = {**out.get(str(k), {}), "passes": k * PASSES, "practice": scores, "average": float(np.mean(list(scores.values())))}
            out[str(number)]["seconds"] = times or out[str(number)].get("seconds")
            path.write_text(json.dumps(out))
            print({k: round(v["average"], 4) for k, v in out.items()}, flush=True)
        elif what == "test":
            call(number, "experiments.rounds", "score", str(number))
        else:
            test(number)
    print("ROUNDS_DONE", flush=True)


if __name__ == "__main__":
    main()
