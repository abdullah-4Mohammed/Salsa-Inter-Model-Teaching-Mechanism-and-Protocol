# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Which options for the manifest, the rounding and the reading help? Public findings only.

Every option goes through the full chain (sender half, hint, receiver half, reader learned on the other
findings), and is scored as in Phase 0.
"""
import json
import pickle
import sys

import numpy as np
import torch

from experiments import settings as cfg
from experiments.data import holdout, load_images, load_table, split
from experiments.metrics import full
from experiments.phase0_networks import FOLDS
from experiments.phase0_reader import fields
from salsa.hint import View
from salsa.reader import Reader, _normal_scores
from salsa.signs import SIGNS, by_side, sign_fields

STEP = 0.15


def signs(table):
    path = cfg.CACHE / "signs.npy"
    if not path.exists():
        np.save(path, sign_fields(load_images(table), np.load(cfg.CACHE / "anatomy.npy", mmap_mode="r")))
    return np.load(path, mmap_mode="r")


def views(table, public, with_signs, sides, ridge):
    a, b = holdout(table, public, 0.5, 11)
    where = {r: k for k, r in enumerate(public)}
    for k, hidden in enumerate(FOLDS):
        seen = [f for f in cfg.PUBLIC_FINDINGS if f not in hidden]
        evidence = np.load(cfg.CACHE / f"evidence_fold{k}.npy", mmap_mode="r")
        made = {}
        for name, r in (("a", a), ("b", b)):
            scalars, cells, s_names, c_names = fields(r, evidence[[where[i] for i in r]], seen)
            if with_signs:
                scalars, s_names = np.concatenate([scalars, signs(table)[r]], 1), s_names + SIGNS
            if sides:
                cells = by_side(cells, len(c_names))
            made[name] = View.of(scalars, cells, s_names, c_names, ridge=ridge)
        for s, r, sr, rr in (("a", "b", a, b), ("b", "a", b, a)):
            yield hidden, made[s], made[r], sr, rr


def scores(view, effect, evidence, share, scalar_ridge, cell_ridge):
    """Matches one rounded difference against the receiver's images in three ways."""
    def solve(x, d, ridge):
        return x @ torch.linalg.solve(x.T @ x / len(x) + torch.diag(ridge), d)
    s, c = view.scalars, view.cells
    one = torch.ones(1, device=s.device)
    rs, rc = one * scalar_ridge, one * cell_ridge
    joint = torch.cat([rs.expand(s.shape[1]), rc.expand(c.shape[1])])
    out = [solve(s, effect, rs.expand(s.shape[1])), solve(c, evidence, rc.expand(c.shape[1])),
           solve(torch.cat([s, c], 1), torch.cat([effect, evidence]), joint)]
    prior = np.full((len(s), 1), np.log(share / (1 - share)))
    return np.concatenate([np.stack([_normal_scores(v) for v in out], 1), prior], 1)


OPTIONS = {
    "named fields, limit 7": dict(),
    "limit 20": dict(limit=20),
    "limit 20, less smoothing": dict(limit=20, cell_ridge=1.0),
    "limit 20, signs": dict(limit=20, with_signs=True),
    "limit 20, sides": dict(limit=20, sides=True),
    "limit 20, signs, sides": dict(limit=20, with_signs=True, sides=True),
    "limit 20, signs, sides, less smoothing": dict(limit=20, with_signs=True, sides=True, cell_ridge=1.0),
    "limit 20, signs, sides, scalar smoothing 0.1": dict(limit=20, with_signs=True, sides=True, scalar_ridge=0.1),
}


def run(table, public, limit=7, with_signs=False, sides=False, scalar_ridge=0.3, cell_ridge=3.0):
    tasks = []
    for hidden, sender, receiver, sr, rr in views(table, public, with_signs, sides, cell_ridge):
        for finding in hidden:
            y = table[finding].to_numpy()
            pos = torch.as_tensor(y[sr] > 0.5, device=sender.scalars.device)
            effect, evidence = [((v[pos].mean(0) - v[~pos].mean(0)) / STEP).round().clamp(-limit, limit) * STEP
                                for v in (sender.scalars, sender.cells)]
            tasks.append({"finding": finding, "y": y[rr],
                          "x": scores(receiver, effect, evidence, float(y[sr].mean()), scalar_ridge, cell_ridge)})
    rows = []
    for t in tasks:
        rest = [o for o in tasks if o["finding"] != t["finding"]]
        reader = Reader().fit([o["x"] for o in rest], [o["y"] for o in rest])
        m = full(t["y"], reader.model.predict_proba(t["x"])[:, 1], float(t["y"].mean()))
        rows.append({"finding": t["finding"], **{k: m[k] for k in ("auroc", "auprc", "recall_at_90_specificity")}})
    return rows


def main(only=None):
    table = load_table()
    public = split(table, 0)["public"]
    path = cfg.RUNS / "vocabulary.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for name, option in OPTIONS.items():
        if name not in out:
            out[name] = run(table, public, **option)
            path.write_text(json.dumps(out))
        mean = {k: round(float(np.mean([r[k] for r in out[name]])), 4) for k in ("auroc", "auprc", "recall_at_90_specificity")}
        print(f"{name:48s}", mean, " ".join(f"{r['finding'][:7]}={r['auroc']:.3f}" for r in out[name][:12]), flush=True)
    print("VOCABULARY_DONE", flush=True)


if __name__ == "__main__":
    main()
