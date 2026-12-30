# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Confirmation at three outside hospitals: Indiana (USA), VinDr-CXR (Vietnam) and CheXpert Plus (Stanford, USA).

Each takes part in two roles, with hospitals of the unused splits in the other roles:
receiver: it has images only, and an NIH hospital confirms the hint;
second hospital: it has its own labels for the named finding and confirms the hint for an NIH receiver. A set needs
MIN_CASES cases of the finding for this role.
Only summary numbers are written.
"""
import json
import pickle
import sys

import numpy as np
import torch

from experiments import settings as cfg
from experiments.check_targets import own_view, public_patterns
from experiments.common import World
from experiments.confirm_practice import ASK, SECONDS, confirm_trial, report, settle
from experiments.outside import SETS, load, manifests
from salsa.describe import DESCRIPTORS
from salsa.eyes import LOOKS
from salsa.hint import View, build
from salsa.manifest import BASE_CHANNELS, BASE_SCALARS

MIN_CASES = 40


def outside_view(name, ridge):
    small, large, _, labels = load(name)
    scalars, cells, looks = manifests(name, small, large)
    names = list(DESCRIPTORS.values())
    return View.of(scalars, cells, BASE_SCALARS + [f"peak_{d}" for d in names], BASE_CHANNELS + names, ridge=ridge,
                   looks=looks, look_names=LOOKS), labels


def main(seeds):
    with open(cfg.CACHE / "checker.pkl", "rb") as f:
        checker = pickle.load(f)
    with open(cfg.CACHE / "confirmer.pkl", "rb") as f:
        confirmer = pickle.load(f)
    path = cfg.RUNS / "confirm_outside.json"
    out = json.loads(path.read_text()) if path.exists() else {"cases": []}
    done = {c["seed"] for c in out["cases"]}
    for seed in [s for s in seeds if s not in done]:
        world = World(seed, whole=True)
        world.images = None
        torch.cuda.empty_cache()
        patterns = public_patterns(world)
        labels = {n: {f: world.labels(f, world.rows[n]) for f in cfg.FINDINGS} for n in cfg.NODES}
        for name in SETS:
            whole, truth = outside_view(name, world.ridge)
            for k, s in enumerate(cfg.NODES):
                finding, other = cfg.NODE_FINDING[s], cfg.NODES[(k + 1) % 3]
                rows = np.flatnonzero(np.isfinite(truth[finding]))
                here, y = whole.part(torch.as_tensor(rows, device=whole.scalars.device)), {finding: truth[finding][rows]}
                sender, nih = own_view(world, s), own_view(world, other)
                own = cfg.NODE_FINDING[other]
                known = {**patterns, own: build(nih, labels[other][own], own, other, label=own)}
                jobs = {"receiver": (here, nih, y, labels[other], patterns)}
                if y[finding].sum() >= MIN_CASES:
                    jobs["second hospital"] = (nih, here, labels[other], y, known)
                for role, (receiver, second, y_r, y_c, patterns_r) in jobs.items():
                    cases = confirm_trial(checker, sender, receiver, second, labels[s], y_r, y_c, finding, cfg.FINDINGS, patterns_r,
                                          np.random.default_rng(seed))
                    out["cases"] += [{**v, "seed": seed, "set": name, "role": role} for v in cases]
                    print(seed, name, role, finding, int(y[finding].sum()), cases[0]["honest"], flush=True)
                del sender, nih, here
        path.write_text(json.dumps(out, default=float))
        del world
        torch.cuda.empty_cache()
    out["result"] = {}
    for role in ("receiver", "second hospital"):
        for kind in SECONDS:
            for ask in ASK:
                use = [v for v in out["cases"] if kind in v and v["role"] == role]
                out["result"][f"{role}|{kind}|{ask}"] = report(use, [settle(checker, confirmer, v, kind, ask) for v in use],
                                                              f"outside hospital as {role}: {kind}, asks {ask}")
    path.write_text(json.dumps(out, default=float))
    print("CONFIRM_OUTSIDE_DONE", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or cfg.SET2_SEEDS)
