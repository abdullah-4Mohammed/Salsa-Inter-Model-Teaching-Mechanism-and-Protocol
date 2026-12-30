# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Does the hint check catch bad hints for the three target findings, at receivers without labels?

Every hint claims the genuine hint's confidence. The checker was taught on public findings only. Labels are used
to build the faulty senders and to say how harmful a hint would be, never by the receiver.
"""
import json
import pickle
import sys

import numpy as np
import torch

from experiments import settings as cfg
from experiments.check_practice import decide, report, trial
from experiments.common import World, transfers
from experiments.phase0_eyes import look_fields
from experiments.phase0_reader import fields
from salsa.hint import View, build


def public_patterns(world):
    """The receiver's own hints for the public findings, from the public reference images it holds."""
    path = cfg.CACHE / "public_patterns_whole.json"
    if not path.exists():
        rows = world.rows["public"]
        view = View.of(*fields(rows, np.asarray(world.evidence[rows]), cfg.PUBLIC_FINDINGS), ridge=world.ridge, **look_fields(rows))
        path.write_text(json.dumps({f: build(view, world.labels(f, rows), f, "public", label=f) for f in cfg.PUBLIC_FINDINGS}))
    return json.loads(path.read_text())


def own_view(world, node):
    """The node's own images only, without the test images."""
    return world.view(node).part(slice(0, len(world.rows[node])))


def main(seeds):
    with open(cfg.CACHE / "checker.pkl", "rb") as f:
        checker = pickle.load(f)
    path = cfg.RUNS / "check_targets.json"
    out = json.loads(path.read_text()) if path.exists() else {"cases": []}
    done = {c["seed"] for c in out["cases"]}
    for seed in [s for s in seeds if s not in done]:
        world = World(seed, whole=True)
        patterns = public_patterns(world)
        labels = {n: {f: world.labels(f, world.rows[n]) for f in cfg.FINDINGS} for n in cfg.NODES}
        for s, r, finding in transfers():
            sender, receiver = own_view(world, s), own_view(world, r)
            own = cfg.NODE_FINDING[r]
            known = {**patterns, own: build(receiver, labels[r][own], own, r, label=own)}
            cases = trial(checker, sender, receiver, labels[s], labels[r], finding, cfg.FINDINGS, known,
                          np.random.default_rng(seed))
            decide(checker, cases)
            out["cases"] += [{**c, "seed": seed, "receiver": r} for c in cases]
        path.write_text(json.dumps(out, default=float))
        print("seed", seed, flush=True)
        del world, sender, receiver
        torch.cuda.empty_cache()
    out["result"] = report(out["cases"])
    for name in cfg.TARGETS:
        print("--", name)
        report([c for c in out["cases"] if c["name"] == name])
    passed = sorted({(c["name"], c["content"]) for c in out["cases"] if c["answer"] == "accept" and c["kind"].startswith("false") and c["harm"] > 0.1})
    print("harmful and accepted at least once:", passed)
    path.write_text(json.dumps(out, default=float))
    print("CHECK_TARGETS_DONE", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or cfg.SEEDS + cfg.SET1_SEEDS)
