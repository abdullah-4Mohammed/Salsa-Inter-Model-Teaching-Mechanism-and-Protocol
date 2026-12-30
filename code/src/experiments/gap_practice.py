# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Practice hints between hospitals of one source and of different sources. Public findings only.

Sender and receiver are parts of the public patients. The second hospital is the third part, or one of the three outside
hospitals, with its own labels for the public findings. No label of a target finding is used. How well each image fits
each hint is kept on the GPU node only, next to the restricted images.
"""
import numpy as np
import torch

from experiments import settings as cfg
from experiments.check_practice import test_hints
from experiments.confirm_practice import ORDERS, thirds
from experiments.data import load_table, split
from experiments.gap import fold_view, prepare, public_labels, read
from experiments.outside import SETS
from experiments.phase0_eyes import look_fields
from experiments.phase0_networks import FOLDS
from experiments.phase0_reader import fields
from experiments.phase0_whole import RIDGE
from salsa.hint import MIN_GROUP, View, build

STORE = cfg.ROOT / "raw" / "gap"


def flat(own):
    """The second hospital's preparation as plain arrays, without its hints."""
    return {f"{k}|{f}": v for f, o in own.items() for k, v in o.items() if k != "hint"}


def main():
    STORE.mkdir(exist_ok=True)
    table = load_table()
    public = split(table, 0)["public"]
    parts, where = thirds(table, public), {r: k for k, r in enumerate(public)}
    by = {n: {f: table[f].to_numpy()[r].astype(float) for f in cfg.PUBLIC_FINDINGS} for n, r in parts.items()}
    usable = [f for f in cfg.PUBLIC_FINDINGS if min(by[n][f].sum() for n in parts) >= 2 * MIN_GROUP]
    outside = {n: public_labels(n) for n in SETS}
    print({n: {f: int(np.nansum(v)) for f, v in o.items()} for n, o in outside.items()}, flush=True)
    for fold, hidden in enumerate(FOLDS):
        evidence = np.load(cfg.CACHE / f"evidence_fold{fold}.npy", mmap_mode="r")
        seen = [f for f in cfg.PUBLIC_FINDINGS if f not in hidden]
        views = {n: View.of(*fields(r, evidence[[where[i] for i in r]], seen), ridge=RIDGE, **look_fields(r)) for n, r in parts.items()}
        own = {n: prepare(views[n], {f: by[n][f] for f in usable}) for n in parts}
        for n in SETS:
            views[n] = fold_view(n, fold, RIDGE)
            own[n] = prepare(views[n], outside[n])
        for n, o in own.items():
            np.savez(STORE / f"own_{fold}_{n}.npz", **flat(o))
        for s, r, c in ORDERS:
            hints = {f"known|{f}": build(views[r], by[r][f], f, "b", label=f) for f in usable}
            for name in [f for f in hidden if f in usable]:
                hints |= {f"{name}|{kind}|{content}|{k}": h for k, (kind, content, h) in
                          enumerate(test_hints(views[s], by[s], name, usable, np.random.default_rng(fold)))}
            here = {**hints, **{f"{n}|{f}": o["hint"] for n in (c, *SETS) for f, o in own[n].items()}}
            np.savez(STORE / f"at_{fold}_{r}_receiver.npz", **{k: read(views[r], h) for k, h in here.items()})
            for n in (c, *SETS):
                np.savez(STORE / f"at_{fold}_{r}_{n}.npz", **{k: read(views[n], h) for k, h in hints.items()})
            print(fold, s, r, len(hints), flush=True)
        del views, own
        torch.cuda.empty_cache()
    print("GAP_PRACTICE_DONE", flush=True)


if __name__ == "__main__":
    main()
