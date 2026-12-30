# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Phase 0: teaches the reader of the full hints, and describes the appearance fields. Public data only."""
import json
import pickle

import numpy as np

from experiments import settings as cfg
from experiments.data import holdout, load_table, split
from experiments.metrics import full
from experiments.phase0_eyes import look_fields
from experiments.phase0_networks import FOLDS
from experiments.phase0_reader import fields
from salsa import reader as reading
from salsa.eyes import COMPONENTS, LOOKS, describe
from salsa.hint import View, build, measure_confidence
from salsa.reader import Reader, match_whole, reader_inputs

RIDGE = 6.0  # smoothing of the located fields, chosen on public findings together with LOOK_RIDGE
READ = {"measurements and places only": [0, 1], "all fields, by label": [0, 1, 2, 3], "by label and opinion": [0, 1, 2, 3, 4]}


def practice_whole(table, public, ridge=RIDGE):
    """As practice_views in phase0_reader, with the appearance fields added."""
    a, b = holdout(table, public, 0.5, 11)
    where = {r: k for k, r in enumerate(public)}
    for k, hidden in enumerate(FOLDS):
        seen = [f for f in cfg.PUBLIC_FINDINGS if f not in hidden]
        evidence = np.load(cfg.CACHE / f"evidence_fold{k}.npy", mmap_mode="r")
        views = {n: View.of(*fields(r, evidence[[where[i] for i in r]], seen), ridge=ridge, **look_fields(r))
                 for n, r in (("a", a), ("b", b))}
        for s, r, sr, rr in (("a", "b", a, b), ("b", "a", b, a)):
            yield k, hidden, views[s], views[r], sr, rr


def columns(use):
    """The reader's inputs that belong to the scores in use: scores, scores times confidence, and the prior."""
    n = len(reading.WHOLE_SCORES)
    return use + [n + k for k in use] + [2 * n]


def main():
    table = load_table()
    public = split(table, 0)["public"]
    tasks = []
    for _, hidden, sender, receiver, sr, rr in practice_whole(table, public):
        for finding in hidden:
            y = table[finding].to_numpy()
            c, _ = measure_confidence(sender, y[sr], finding, "public-a")
            hint = build(sender, y[sr], finding, "public-a", label=finding, confidence=c)
            tasks.append({"finding": finding, "x": reader_inputs(match_whole(receiver, hint), hint), "y": y[rr],
                          "bytes": len(json.dumps(hint))})
            print(finding, round(c, 2), tasks[-1]["bytes"], flush=True)
    out = {}
    for name, use in READ.items():
        rows = []
        for t in tasks:
            rest = [o for o in tasks if o["finding"] != t["finding"]]
            reader = Reader().fit([o["x"][:, columns(use)] for o in rest], [o["y"] for o in rest])
            m = full(t["y"], reader.model.predict_proba(t["x"][:, columns(use)])[:, 1], float(t["y"].mean()))
            rows.append({"finding": t["finding"], **{k: m[k] for k in ("auroc", "auprc", "recall_at_90_specificity")}})
        out[name] = rows
        print(f"{name:32s}", {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ("auroc", "auprc", "recall_at_90_specificity")},
              " ".join(f"{r['finding'][:7]}={r['auroc']:.3f}" for r in rows), flush=True)
    reader = Reader().fit([t["x"] for t in tasks], [t["y"] for t in tasks])
    with open(cfg.CACHE / "reader_whole.pkl", "wb") as f:
        pickle.dump({"reader": reader, "ridge": RIDGE}, f)
    print("reader weights", dict(zip(reading.WHOLE_SCORES, reader.model.coef_[0][:5].round(2).tolist())), flush=True)

    rows = np.random.default_rng(1).permutation(public)[:12000]
    view = View.of(*fields(rows, np.load(cfg.CACHE / "evidence_full.npy", mmap_mode="r")[rows], cfg.PUBLIC_FINDINGS), **look_fields(rows))
    texts, known = describe(view.looks.reshape(len(rows), COMPONENTS, -1), view.scalars, view.scalar_names)
    out["descriptions"] = {n: {"text": t, "explained": round(float(k), 3)} for n, t, k in zip(LOOKS, texts, known)}
    print("share of the look fields that named measurements explain: mean", known.mean().round(3), "highest", known.max().round(3),
          "|", LOOKS[0], texts[0], "|", LOOKS[1], texts[1], flush=True)
    (cfg.RUNS / "phase0_whole.json").write_text(json.dumps(out))
    print("PHASE0_WHOLE_DONE", flush=True)


if __name__ == "__main__":
    main()
