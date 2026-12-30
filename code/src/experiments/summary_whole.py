# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Turns the saved scores into tables, for the first set of splits and three further splits."""
import json
import sys

import numpy as np

from experiments import settings as cfg
from experiments.common import transfers
from experiments.data import load_table
from experiments.main_whole import chosen_share
from experiments.metrics import compare, full
from salsa.hint import SIZE_BANDS

V2 = ["whole_hint", "whole_copy", "whole_scrambled_hint", "whole_wrong_hint", "classifier", "distil_fields"]
OTHERS = ["distil", "distil_copy", "distil_with_targets", "model_transfer", "own_labels_whole"]
PAIRS = [("salsa_full", o) for o in ("salsa_basic", "whole_hint", "fedavg", "fedavg_best", "distil_copy", "distil_with_targets",
                                   "model_transfer", "classifier", "distil_fields", "own_labels_whole", "pooled")]
SHOWN = ("auroc", "auprc", "recall_at_90_specificity")


def ranks(v):
    return (np.argsort(np.argsort(v)) + 0.5) / len(v)


def average(dicts):
    return {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]}


def collect(seeds, table, share):
    patients = table["patient"].to_numpy()
    measures, intervals = {}, {}
    for seed in seeds:
        z = {}
        for name in ("main", "labels", "trained", "whole"):
            z.update(np.load(cfg.RUNS / f"{name}_seed{seed}.npz"))
        rows = z["rows"]
        rounds = sorted(int(k.split("|")[0][12:]) for k in z if k.startswith("fedavg_round") and k.endswith("Effusion"))
        for s, r, finding in transfers():
            key, y = f"{s}>{r}", table[finding].to_numpy()[rows]
            scores = {m: z[f"{m}|{key}"] for m in V2 + OTHERS}
            scores["salsa_basic"] = ranks(z[f"salsa_copy|{key}"]) + ranks(z[f"salsa_hint|{key}"])
            scores["salsa_full"] = share * ranks(z[f"whole_copy|{key}"]) + (1 - share) * ranks(z[f"whole_hint|{key}"])
            by_round = [z[f"fedavg_round{k}|{finding}"] for k in rounds]
            # the best round is picked on the test labels, which favours federated averaging
            best = int(np.argmax([full(y, v, 0.05)["auroc"] for v in by_round]))
            scores |= {"fedavg": by_round[-1], "fedavg_best": by_round[best], "pooled": z[f"pooled|{finding}"]}
            band = json.loads((cfg.RUNS / f"hint_whole_{s}_seed{seed}.json").read_text())["size_band"]
            rate = (SIZE_BANDS[band] + SIZE_BANDS[band + 1]) / 2
            for m, v in scores.items():
                measures.setdefault(finding, {}).setdefault(m, []).append({"split": seed, "pair": key, **full(y, v, rate)})
            intervals.setdefault(finding, []).append(compare(y, scores, patients[rows], PAIRS, times=300))
    numbers = [k for k, v in measures[cfg.TARGETS[0]]["salsa_full"][0].items() if k not in ("split", "pair")]
    means = {f: {m: {k: float(np.mean([v[k] for v in rows])) for k in numbers} for m, rows in by.items()} for f, by in measures.items()}
    return {"by_case": measures, "by_finding": means, "mean": {m: average([means[f][m] for f in means]) for m in means[cfg.TARGETS[0]]},
            # the test sets of different splits share patients, so limits are averaged and not narrowed
            "intervals": {f: {n: average([d[n] for d in v]) for n in v[0]} for f, v in intervals.items()}}


def outside(seeds):
    out = {}
    for seed in seeds:
        for name, by in json.loads((cfg.RUNS / f"outside_seed{seed}.json").read_text()).items():
            for finding, v in by.items():
                cell = out.setdefault(name, {}).setdefault(finding, {"positives": v["positives"], "images": v["images"], "runs": [], "intervals": []})
                cell["runs"].append(v["measures"])
                cell["intervals"].append(v["intervals"])
    for by in out.values():
        for cell in by.values():
            runs, limits = cell.pop("runs"), cell.pop("intervals")
            cell["measures"] = {m: average([r[m] for r in runs]) for m in runs[0]}
            cell["intervals"] = {n: average([d[n] for d in limits]) for n in limits[0]}
    return out


def main():
    table, share, out = load_table(), chosen_share(), {}
    print("weight of the trained copy", share)
    for name, seeds in (("first set", cfg.SET1_SEEDS), ("further splits", cfg.SEEDS)):
        out[name] = collect(seeds, table, share)
        print("==", name)
        for m, v in sorted(out[name]["mean"].items(), key=lambda kv: -kv[1]["auroc"]):
            print(f"{m:22s}", {k: round(v[k], 3) for k in SHOWN},
                  " ".join(f"{f[:6]}={out[name]['by_finding'][f][m]['auroc']:.3f}/{out[name]['by_finding'][f][m]['recall_at_90_specificity']:.3f}" for f in cfg.TARGETS))
        for f, v in out[name]["intervals"].items():
            print(f, {n.replace("salsa_full minus ", "- "): [round(x, 3) for x in (d["difference"], d["low"], d["high"])] for n, d in v.items() if "minus" in n})
    if "inside" not in sys.argv:
        out["outside"] = outside(cfg.SEEDS + cfg.SET1_SEEDS)
        for name, by in out["outside"].items():
            for f, v in by.items():
                print(name, f, v["positives"], "of", v["images"], {m: [round(a[k], 3) for k in ("auroc", "recall_at_90_specificity")] for m, a in v["measures"].items()})
    (cfg.RUNS / "summary_whole.json").write_text(json.dumps(out))
    print("SUMMARY_WHOLE_DONE")


if __name__ == "__main__":
    main()
