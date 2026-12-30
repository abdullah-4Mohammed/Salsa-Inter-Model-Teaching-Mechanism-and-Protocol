# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Tests of the mechanism that train the receiver's model.

Runs with the smallest of the three networks at every node, so that differences come from the part being
tested and not from the network, and on three transfers that cover the three findings.
"""
import json
import subprocess
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

from experiments import settings as cfg
from experiments.mechanism_hint import damaged_labels
from experiments.common import RECIPE, World
from experiments.data import holdout
from experiments.dev_learning import load_start
from experiments.main_exchange import scrambled
from experiments.metrics import auroc
from experiments.nets import fit, predict
from salsa.hint import SIZE_BANDS
from salsa.learn import REJECT, Checkpoint, Policy, decide, soft_targets
from salsa.reader import match

PAIRS = [("A", "B", "Cardiomegaly"), ("B", "C", "Effusion"), ("C", "A", "Pneumothorax")]
FEW = [0, 10, 50, 200, 1000, None]


class Bench:
    """One receiver learning one finding."""

    def __init__(self, world, sender, receiver, finding, hint):
        self.w, self.r, self.finding, self.hint = world, receiver, finding, hint
        self.rows, self.test = world.rows[receiver], world.rows["test"]
        self.y, self.y_test = world.labels(finding, self.rows), world.labels(finding, self.test)
        self.chance = world.read(receiver, hint)[0]

    def model(self):
        m = load_start("resnet18", len(cfg.PUBLIC_FINDINGS))
        m.new_head("own")
        path = cfg.CACHE / f"mechanism_{self.r}_seed{self.w.seed}.pt"
        if path.exists():
            m.load_state_dict(torch.load(path))
        else:
            own = self.w.labels(cfg.NODE_FINDING[self.r], self.rows)
            fit(m, self.w.images, self.rows, own, epochs=5, seed=self.w.seed)
            torch.save(m.state_dict(), path)
        return m

    def train(self, target, weight=None, model=None, tag="new", rows=None, train_trunk=False, epochs=5):
        m = model or self.model()
        if tag not in m.parts:
            m.add_part(tag)
        rows = self.rows if rows is None else rows
        fit(m, self.w.images, rows, target, weight, tag, epochs=epochs, train_trunk=train_trunk, seed=self.w.seed)
        return m

    def auc(self, m, tag="new"):
        return auroc(self.y_test, predict(m, self.w.images, self.test, tag)[:, 0])


def label_levels(b, rng):
    """From no labels to all labels, with and without the hint."""
    out = {}
    order = rng.permutation(len(b.rows))
    soft, weight = soft_targets(b.chance, b.hint, RECIPE["style"])
    for few in FEW:
        n = len(order) if few is None else few
        known = np.zeros(len(order), bool)
        known[order[:n]] = True
        row = {"positives among them": int(b.y[known].sum())}
        if known.sum() and b.y[known].sum():
            row["labels only"] = b.auc(b.train(b.y[known], rows=b.rows[known], epochs=max(5, min(40, 20000 // max(n, 1)))))
        share = max(1.0, 0.1 * len(order) / max(n, 1)) if n else 1.0  # few labels count more each
        row["hint and labels"] = b.auc(b.train(np.where(known, b.y, soft), np.where(known, share, weight * (few is not None))))
        out["all" if few is None else few] = row
    return out


def soft_or_hard(b):
    """Soft membership against a hard yes/no assignment of the same images."""
    band = b.hint["size_band"]
    share = (SIZE_BANDS[band] + SIZE_BANDS[band + 1]) / 2
    hard = (b.chance >= np.quantile(b.chance, 1 - share)).astype(float)
    soft, weight = soft_targets(b.chance, b.hint, RECIPE["style"])
    return {"soft": b.auc(b.train(soft, weight)), "hard": b.auc(b.train(hard))}


def isolation(b):
    """Existing skill before and after learning, isolated part against whole-network change."""
    own_y = b.w.labels(cfg.NODE_FINDING[b.r], b.test)
    m = b.model()
    before = auroc(own_y, predict(m, b.w.images, b.test)[:, 0])
    soft, weight = soft_targets(b.chance, b.hint, RECIPE["style"])
    m = b.train(soft, weight, model=m)
    out = {"old skill before": before, "old skill after, isolated part": auroc(own_y, predict(m, b.w.images, b.test)[:, 0]),
           "new skill, isolated part": b.auc(m)}
    path = cfg.CACHE / "retained.pt"
    torch.save(m.state_dict(), path)
    alone = json.loads(subprocess.run(
        [sys.executable, "-m", "experiments.retained", str(path), str(b.w.seed), b.finding],
        capture_output=True, text=True, check=True).stdout.splitlines()[-1])
    out["new skill, model reloaded alone without sender or hint"] = alone["auroc"]
    whole = b.train(soft, weight, model=b.model(), train_trunk=True)
    out["old skill after, whole network changed"] = auroc(own_y, predict(whole, b.w.images, b.test)[:, 0])
    out["new skill, whole network changed"] = b.auc(whole)
    return out


def wrong_labels(b, rng):
    """The receiver has labels, but many are wrong. The hint may override them when more confident."""
    out = {}
    pos, neg = np.flatnonzero(b.y > 0.5), np.flatnonzero(b.y < 0.5)
    for error in (0.0, 0.3, 0.6):
        given = b.y.copy()
        flip = int(error * len(pos))
        given[rng.permutation(pos)[:flip]] = 0
        given[rng.permutation(neg)[:flip]] = 1
        own, _ = b.w.make_hint(b.r, finding=b.finding, labels=given)
        action = decide(b.hint["confidence"], Policy(), own["confidence"])
        fixed = given.copy()
        if action != REJECT:
            band = b.hint["size_band"]
            share = (SIZE_BANDS[band] + SIZE_BANDS[band + 1]) / 2
            fixed[b.chance >= np.quantile(b.chance, 1 - share / 2)] = 1
            fixed[(given == 1) & (b.chance <= np.quantile(b.chance, 0.5))] = 0

        def f1(v):
            return float(2 * ((v == 1) & (b.y == 1)).sum() / ((v == 1).sum() + (b.y == 1).sum()))
        out[f"{error:.0%} of positives mislabelled"] = {
            "hint confidence": b.hint["confidence"], "own label confidence": own["confidence"], "action": action,
            "label F1 before": f1(given), "label F1 after": f1(fixed),
            "auroc with own labels": b.auc(b.train(given)), "auroc after override": b.auc(b.train(fixed))}
    return out


def _stability(m, images, rows, tag):
    a = predict(m, images, rows, tag)[:, 0]
    torch.manual_seed(1)
    return float(spearmanr(a, predict(m, images, rows, tag, flip_shift=True)[:, 0])[0])


def gate_and_rollback(b, others, rng):
    """Good and bad hints reach a receiver that has 100 labelled cases of its own."""
    w, out = b.w, {}
    order = rng.permutation(len(b.rows))
    known = np.zeros(len(order), bool)
    known[order[:2000]] = True
    y_sender = w.labels(b.finding, w.rows[others["sender"]])
    noisy, _ = w.make_hint(others["sender"], labels=damaged_labels(y_sender, 100, 0.9, rng))
    cases = {"good": b.hint, "random labels": noisy, "scrambled": scrambled(b.hint, w.seed),
             "wrong finding": {**others["wrong"], "confidence": b.hint["confidence"], "size_band": b.hint["size_band"]}}
    train_rows, check_rows = holdout(w.table, b.rows, 0.2, w.seed)
    where = {r: k for k, r in enumerate(b.rows)}
    tr, ck = np.array([where[r] for r in train_rows]), np.array([where[r] for r in check_rows])
    own_check = w.labels(cfg.NODE_FINDING[b.r], check_rows)
    start = b.model()
    base = b.train(np.where(known, b.y, 0)[tr][known[tr]], rows=train_rows[known[tr]], epochs=20, model=start)
    base_auc = b.auc(base)
    labelled = ck[known[ck]]
    for name, hint in cases.items():
        scores = match(w.view(b.r), hint)
        n = len(b.rows)
        coherence = float(spearmanr(scores["expected_effect"][:n].cpu(), scores["evidence"][:n].cpu())[0])
        action = decide(hint["confidence"], Policy())
        chance = w.read(b.r, hint)[0]
        soft, weight = soft_targets(chance, hint, RECIPE["style"])
        safe = Checkpoint(base)
        own_before = auroc(own_check, predict(base, w.images, check_rows)[:, 0])
        target_before = auroc(b.y[labelled], predict(base, w.images, b.rows[labelled], "new")[:, 0])
        b.train(np.where(known, b.y, soft)[tr], np.where(known, 1.0, weight)[tr], rows=train_rows, model=base,
                train_trunk=True)
        own_after = auroc(own_check, predict(base, w.images, check_rows)[:, 0])
        target_after = auroc(b.y[labelled], predict(base, w.images, b.rows[labelled], "new")[:, 0])
        result = b.auc(base)
        checks = {"coherence": coherence, "stability": _stability(base, w.images, check_rows, "new"),
                  "old skill change": own_after - own_before, "few-label change": target_after - target_before}
        safe.restore(base)
        out[name] = {"confidence": hint["confidence"], "action": action, "auroc before": base_auc,
                     "auroc if applied": result, **checks,
                     "restored exactly": abs(b.auc(base) - base_auc) < 1e-9}
    return out


def rounds(b, rng):
    """More of the receiver's own unlabelled images arrive, then exchange repeats."""
    out = {}
    order = rng.permutation(len(b.rows))
    soft, weight = soft_targets(b.chance, b.hint, RECIPE["style"])
    for share in (0.1, 0.25, 0.5, 1.0):
        pick = order[:int(share * len(order))]
        out[f"{share:.0%} of images"] = b.auc(b.train(soft[pick], weight[pick], rows=b.rows[pick],
                                                     epochs=int(min(20, 5 / share))))

    def ranks(v):
        return (np.argsort(np.argsort(v)) + 0.5) / len(v)
    chance = b.chance
    for k in (2, 3):  # each half is judged by a model trained on the other half
        own, half = np.zeros(len(order)), np.random.default_rng(k).random(len(order)) < 0.5
        for part in (half, ~half):
            t, wt = soft_targets(chance[part], b.hint, RECIPE["style"])
            own[~part] = predict(b.train(t, wt, rows=b.rows[part]), b.w.images, b.rows[~part], "new")[:, 0]
        chance = (ranks(own) + ranks(b.chance)) / 2
        t, wt = soft_targets(chance, b.hint, RECIPE["style"])
        out[f"round {k}"] = b.auc(b.train(t, wt))
    return out


def main(seed, only=None):
    world = World(seed)
    hints = {n: world.make_hint(n)[0] for n in cfg.NODES}
    path = cfg.RUNS / f"mechanism_learning_seed{seed}.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for s, r, finding in PAIRS:
        b = Bench(world, s, r, finding, hints[s])
        third = next(n for n in cfg.NODES if n not in (s, r))
        tests = {
            "isolation": lambda: isolation(b), "soft_or_hard": lambda: soft_or_hard(b),
            "label_levels": lambda: label_levels(b, np.random.default_rng(seed)),
            "wrong_labels": lambda: wrong_labels(b, np.random.default_rng(seed)),
            "gate_and_rollback": lambda: gate_and_rollback(
                b, {"sender": s, "wrong": hints[third]}, np.random.default_rng(seed)),
            "rounds": lambda: rounds(b, np.random.default_rng(seed)),
        }
        for name, test in tests.items():
            if (only and name not in only) or f"{s}>{r}" in out.get(name, {}):
                continue
            out.setdefault(name, {})[f"{s}>{r}"] = test()
            print(name, f"{s}>{r}", finding, json.dumps(out[name][f"{s}>{r}"], default=float), flush=True)
            path.write_text(json.dumps(out, default=float))
    print(f"MECHANISM_LEARNING_DONE_{seed}", flush=True)


if __name__ == "__main__":
    for s in [int(a) for a in sys.argv[1:]] or cfg.SEEDS:
        main(s)
