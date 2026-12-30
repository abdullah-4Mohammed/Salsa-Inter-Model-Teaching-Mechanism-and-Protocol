# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Turns the saved scores of the main runs into the tables of the report."""
import json

import numpy as np

from experiments import settings as cfg
from experiments.common import transfers
from experiments.data import load_table
from experiments.metrics import compare, full
from salsa.hint import SIZE_BANDS

SAVED = ["salsa", "salsa_hint", "scrambled", "scrambled_hint", "wrong", "wrong_hint", "prototype", "prototype_hint",
         "distil", "distil_with_targets", "model_transfer", "own_labels", "own_labels_whole",
         "salsa_copy", "scrambled_copy", "wrong_copy", "distil_copy"]
JOINED = {f"{m}_trained": (f"{m}_copy", f"{m}_hint") for m in ("salsa", "scrambled", "wrong")}
METHODS = SAVED + list(JOINED) + ["fedavg", "fedavg_best", "pooled"]
PAIRS = [("salsa", o) for o in ("salsa_hint", "scrambled", "wrong")] + \
        [("salsa_trained", o) for o in ("salsa", "salsa_hint", "salsa_copy", "scrambled_trained", "wrong_trained", "prototype",
                                        "distil", "distil_copy", "distil_with_targets", "model_transfer", "fedavg",
                                        "fedavg_best", "own_labels_whole", "pooled")] + \
        [("salsa_copy", "salsa_hint")]


def ranks(v):
    return (np.argsort(np.argsort(v)) + 0.5) / len(v)


def main():
    table = load_table()
    patients = table["patient"].to_numpy()
    measures, intervals = {}, {}
    for seed in cfg.SEEDS:
        z = {}
        for name in ("main", "labels", "trained"):
            z.update(np.load(cfg.RUNS / f"{name}_seed{seed}.npz"))
        rows = z["rows"]
        rounds = sorted(int(k.split("|")[0][12:]) for k in z if k.startswith("fedavg_round") and k.endswith("Effusion"))
        for s, r, finding in transfers():
            y = table[finding].to_numpy()[rows]
            scores = {m: z[f"{m}|{s}>{r}"] for m in SAVED}
            scores |= {m: ranks(scores[a]) + ranks(scores[b]) for m, (a, b) in JOINED.items()}
            by_round = [z[f"fedavg_round{k}|{finding}"] for k in rounds]
            # the best round is picked on the test labels, which favours federated averaging
            best = int(np.argmax([full(y, v, 0.05)["auroc"] for v in by_round]))
            scores |= {"fedavg": by_round[-1], "fedavg_best": by_round[best], "pooled": z[f"pooled|{finding}"]}
            band = json.loads((cfg.RUNS / f"hint_{s}_seed{seed}.json").read_text())["size_band"]
            rate = (SIZE_BANDS[band] + SIZE_BANDS[band + 1]) / 2
            key = f"{finding} {s}>{r}"
            for m, v in scores.items():
                measures.setdefault(key, {}).setdefault(m, []).append(full(y, v, rate))
            intervals.setdefault(key, []).append(compare(y, scores, patients[rows], PAIRS, times=300))

    def average(dicts):
        return {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]}
    out = {"measures": {k: {m: average(v) for m, v in by.items()} for k, by in measures.items()}, "by_split": measures}
    # The three test sets share patients, so the limits are averaged and not narrowed.
    out["intervals"] = {k: {n: average([d[n] for d in v]) for n in v[0]} for k, v in intervals.items()}
    out["mean"] = {m: average([out["measures"][c][m] for c in out["measures"]]) for m in METHODS}
    for key in out["measures"]:
        print(key, {m: round(v["auroc"], 3) for m, v in out["measures"][key].items()})
        for n, v in out["intervals"][key].items():
            if "minus" in n:
                print("   ", n, round(v["difference"], 3), round(v["low"], 3), round(v["high"], 3))
        print("    lower limits", {n: round(v["low"], 3) for n, v in out["intervals"][key].items()
                                   if n in ("salsa", "salsa_trained")})
    for m, v in out["mean"].items():
        print(f"{m:20s}", {k: round(x, 3) for k, x in v.items() if k not in ("positives", "n")})
    (cfg.RUNS / "summary.json").write_text(json.dumps(out))
    print("SUMMARY_DONE")


if __name__ == "__main__":
    main()
