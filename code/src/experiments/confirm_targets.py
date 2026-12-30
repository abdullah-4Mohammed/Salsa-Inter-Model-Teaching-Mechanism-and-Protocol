# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""A second hospital confirms hints for the three target findings, on three unused splits.

Sender, receiver and second hospital are the three nodes in every order. The second hospital has its own labels for
the finding that the hint names. The receiver has none; its labels only describe how harmful a hint would be. The
first check, the confirmation and all limits were taught on public findings only.
"""
import json
import pickle
import sys

import numpy as np
import torch

from experiments import settings as cfg
from experiments.check_targets import own_view, public_patterns
from experiments.common import World, transfers
from experiments.confirm_practice import ASK, SECONDS, confirm_trial, report, settle
from experiments.metrics import full
from salsa.hint import SIZE_BANDS, build


def ranks(v):
    return (np.argsort(np.argsort(v)) + 0.5) / len(v)


def two_hints(world, s, r, c, finding):
    """Test scores of the stored hint of the sender, of the second hospital, and of both read together."""
    y, out = world.labels(finding, world.rows["test"]), {}
    first, second = world.make_hint(s, finding)[0], world.make_hint(c, finding)[0]
    a, b = (ranks(world.read(r, h)[1]) for h in (first, second))
    rate = (SIZE_BANDS[first["size_band"]] + SIZE_BANDS[first["size_band"] + 1]) / 2
    for name, v in (("one hint", a), ("the other hint", b), ("both hints", a + b)):
        out[name] = full(y, v, rate)
    return out, len(json.dumps(first, separators=(",", ":"))), len(json.dumps(second, separators=(",", ":")))


def main(seeds):
    with open(cfg.CACHE / "checker.pkl", "rb") as f:
        checker = pickle.load(f)
    with open(cfg.CACHE / "confirmer.pkl", "rb") as f:
        confirmer = pickle.load(f)
    path = cfg.RUNS / "confirm_targets.json"
    out = json.loads(path.read_text()) if path.exists() else {"cases": [], "reading": []}
    done = {c["seed"] for c in out["cases"]}
    for seed in [s for s in seeds if s not in done]:
        world = World(seed, whole=True)
        world.images = None  # only the finished fields are needed here
        torch.cuda.empty_cache()
        patterns = public_patterns(world)
        labels = {n: {f: world.labels(f, world.rows[n]) for f in cfg.FINDINGS} for n in cfg.NODES}
        for s, r, finding in transfers():
            c = next(n for n in cfg.NODES if n not in (s, r))
            sender, receiver, second = (own_view(world, n) for n in (s, r, c))
            own = cfg.NODE_FINDING[r]
            known = {**patterns, own: build(receiver, labels[r][own], own, r, label=own)}
            cases = confirm_trial(checker, sender, receiver, second, labels[s], labels[r], labels[c], finding, cfg.FINDINGS, known,
                                  np.random.default_rng(seed))
            out["cases"] += [{**v, "seed": seed, "receiver": r} for v in cases]
            reading, one, two = two_hints(world, s, r, c, finding)
            out["reading"].append({"seed": seed, "sender": s, "receiver": r, "second": c, "finding": finding, "scores": reading,
                                   "bytes": [one, two]})
            print(seed, s, r, c, finding, cases[0]["honest"], cases[0]["weak"], {k: round(v["auroc"], 3) for k, v in reading.items()}, flush=True)
            del sender, receiver, second
        path.write_text(json.dumps(out, default=float))
        del world
        torch.cuda.empty_cache()
    out["result"] = {}
    for kind in SECONDS:
        for ask in ASK:
            use = [v for v in out["cases"] if kind in v]
            out["result"][f"{kind}|{ask}"] = report(use, [settle(checker, confirmer, v, kind, ask) for v in use], f"{kind}, asks {ask}")
    path.write_text(json.dumps(out, default=float))
    print("CONFIRM_TARGETS_DONE", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or cfg.SET2_SEEDS)
