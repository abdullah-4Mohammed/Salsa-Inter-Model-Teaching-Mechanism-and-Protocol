# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Everything an experiment needs for one random split: data, manifests, trained nodes and hints."""
import json
import pickle
import time
from contextlib import contextmanager

import numpy as np
import torch

from experiments import settings as cfg
from experiments.data import load_images, load_table, split
from experiments.dev_learning import load_start
from experiments.nets import DEVICE, fit, predict
from experiments.phase0_eyes import look_fields
from experiments.phase0_reader import fields
from salsa.describe import DESCRIPTORS
from salsa.hint import View, build, measure_confidence
from salsa.learn import soft_targets
from salsa.protocol import Node, stack_digest
from salsa.reader import match, match_whole

RECIPES = {"chance": {"style": "chance", "epochs": 5}, "ranked": {"style": "ranked", "epochs": 5},
           "ranked_long": {"style": "ranked", "epochs": 10}}


def chosen_recipe():
    """The isolated way of learning that did best on public findings in dev_learning."""
    results = json.loads((cfg.RUNS / "dev_learning.json").read_text())
    best = max(RECIPES, key=lambda name: np.mean([r[name] for r in results]))
    return {**RECIPES[best], "train_trunk": False}


RECIPE = chosen_recipe()


class Meter:
    """Time and peak GPU memory of each named step."""

    def __init__(self):
        self.steps = {}

    @contextmanager
    def __call__(self, name):
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        yield
        torch.cuda.synchronize()
        s = self.steps.setdefault(name, {"seconds": 0.0, "peak_mb": 0.0, "times": 0})
        s["seconds"] += time.time() - start
        s["peak_mb"] = max(s["peak_mb"], (torch.cuda.max_memory_allocated() - base) / 1e6)
        s["times"] += 1


class World:
    """The three nodes and the test set for one seed."""

    def __init__(self, seed, whole=False):
        """whole: use the full manifests, hints and reader, with appearance values."""
        self.seed, self.whole = seed, whole
        self.table = load_table()
        self.images = torch.from_numpy(np.array(load_images(self.table))).to(DEVICE)
        self.rows = split(self.table, seed)
        self.patients = self.table["patient"].to_numpy()
        taught = cfg.CACHE / ("reader_whole.pkl" if whole else "reader.pkl")
        with open(taught, "rb") as f:
            saved = pickle.load(f)
        self.reader, self.ridge = saved["reader"], saved["ridge"]
        self.evidence = np.load(cfg.CACHE / "evidence_full.npy", mmap_mode="r")
        self.meter = Meter()
        self.views = {}
        skill = taught.read_bytes() + (cfg.CACHE / "descriptor_full.pt").read_bytes()
        skill += (cfg.CACHE / "eyes_shared.pt").read_bytes() if whole else b""
        digest = stack_digest(skill)
        self.nodes = {n: Node(n, digest) for n in cfg.NODES}
        for a in self.nodes.values():
            a.vocabulary |= {f"peak_{name}" for name in DESCRIPTORS.values()}
            for b in self.nodes.values():
                if a is not b:
                    a.know(b)
        for a in self.nodes.values():
            for b in self.nodes.values():
                if a is not b:
                    b.receive(a.handshake())

    def labels(self, finding, rows):
        return self.table[finding].to_numpy()[rows]

    def view(self, node):
        """The node's own images followed by the test images, scaled by the node's own averages only."""
        if node not in self.views:
            own, test = self.rows[node], self.rows["test"]
            both = np.concatenate([own, test])
            parts = fields(both, np.asarray(self.evidence[both]), cfg.PUBLIC_FINDINGS)
            added = look_fields(both) if self.whole else {}
            self.views[node] = View.of(*parts, ridge=self.ridge, reference=np.arange(len(own)), **added)
        return self.views[node]

    def train_node(self, node, finding=None, epochs=5):
        """Phase 2: the node trains its own model on its own labels."""
        path = cfg.CACHE / f"node_{node}_seed{self.seed}.pt"
        model = load_start(cfg.NODE_ARCH[node], len(cfg.PUBLIC_FINDINGS))
        model.new_head("own")
        if path.exists():
            model.load_state_dict(torch.load(path))
            return model
        with self.meter(f"phase2_{node}"):
            y = self.labels(finding or cfg.NODE_FINDING[node], self.rows[node])
            fit(model, self.images, self.rows[node], y, epochs=epochs, seed=self.seed)
        torch.save(model.state_dict(), path)
        return model

    def make_hint(self, sender, finding=None, labels=None, **options):
        """The sender builds and rates its own hint. Only its own rows are used."""
        finding = finding or cfg.NODE_FINDING[sender]
        rows = self.rows[sender]
        y = self.labels(finding, rows) if labels is None else labels
        own = self.view(sender).part(slice(0, len(rows)))
        c, parts = measure_confidence(own, y, f"pattern-{sender}", sender, seed=self.seed)
        return build(own, y, f"pattern-{sender}", sender, label=finding, confidence=c, **options), parts

    def read(self, receiver, hint, use=None):
        """Match scores and soft targets: (own rows, test rows) for each."""
        scores = (match_whole if self.whole else match)(self.view(receiver), hint, *([use] if use else []))
        n = len(self.rows[receiver])
        own = {k: v[:n] for k, v in scores.items()}
        test = {k: v[n:] for k, v in scores.items()}
        return self.reader(own, hint), self.reader(test, hint)

    def learn(self, model, receiver, tag, chance, hint, scale=1.0, **change):
        """Phase 4 learning in an isolated part, on the receiver's own images."""
        r = {**RECIPE, **change}
        t, w = soft_targets(chance, hint, r.pop("style"))
        model.add_part(tag)
        return fit(model, self.images, self.rows[receiver], t, w * scale, tag, seed=self.seed, **r)

    def score_test(self, model, tag="own"):
        return predict(model, self.images, self.rows["test"], tag)[:, 0]


def transfers():
    """All six (sender, receiver, finding) pairs."""
    return [(s, r, cfg.NODE_FINDING[s]) for s in cfg.NODES for r in cfg.NODES if s != r]
