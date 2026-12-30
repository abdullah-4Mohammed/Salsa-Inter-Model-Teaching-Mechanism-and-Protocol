# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Every method on the third set of splits, and learning from two hints next to learning from one.

Same tables and same rules as summary_whole and summary_confirm, which hold the other sets of splits. The answers on hints are in
gap_targets.
"""
import json

import numpy as np

from experiments import settings as cfg
from experiments.common import transfers
from experiments.data import load_table
from experiments.main_whole import chosen_share
from experiments.metrics import compare, full
from experiments.summary_confirm import fewer_passes
from experiments.summary_whole import SHOWN, average, collect, ranks

SECOND = {"two_near": "second hint from the same source", "two_far": "second hint from another health system"}


def two_hints(table, share):
    """The final score with one hint and with two, and their parts."""
    patients, cells, limits = table["patient"].to_numpy(), {}, {}
    for seed in cfg.SET3_SEEDS:
        z = {}
        for name in ("main", "whole", "teachers"):
            z.update(np.load(cfg.RUNS / f"{name}_seed{seed}.npz"))
        for s, r, finding in transfers():
            key, y, scores = f"{s}>{r}", table[finding].to_numpy()[z["rows"]], {}
            for tag in ("whole", *SECOND):
                copy, hint = ranks(z[f"{tag}_copy|{key}"]), ranks(z[f"{tag}_hint|{key}"])
                scores |= {f"{tag}_final": share * copy + (1 - share) * hint, f"{tag}_copy": copy, f"{tag}_hint": hint}
            scores |= {f"{tag}_second": z[f"{tag}_second|{key}"] for tag in SECOND}
            for tag, v in scores.items():
                cells.setdefault(tag, []).append({"finding": finding, **full(y, v, 0.05)})
            pairs = [(f"{tag}_{part}", f"whole_{part}") for tag in SECOND for part in ("final", "copy", "hint")]
            limits.setdefault(finding, []).append(compare(y, scores, patients[z["rows"]], pairs, times=300))
    return {"mean": {t: {k: float(np.mean([c[k] for c in v])) for k in SHOWN} for t, v in cells.items()},
            "by_finding": {t: {f: {k: float(np.mean([c[k] for c in v if c["finding"] == f])) for k in SHOWN} for f in cfg.TARGETS} for t, v in cells.items()},
            "better in": {t: sum(a["auroc"] > b["auroc"] for a, b in zip(cells[f"{t}_final"], cells["whole_final"])) for t in SECOND},
            "cases": len(cells["whole_final"]),
            "intervals": {f: {n: average([d[n] for d in v]) for n in v[0] if "minus" in n} for f, v in limits.items()}}


def main():
    table, share = load_table(), chosen_share()
    out = {"third set": collect(cfg.SET3_SEEDS, table, share), "fewer passes": fewer_passes(table, share, cfg.SET3_SEEDS),
           "two hints": two_hints(table, share)}
    for m, v in sorted(out["third set"]["mean"].items(), key=lambda kv: -kv[1]["auroc"]):
        print(f"{m:22s}", {k: round(v[k], 3) for k in SHOWN})
    for part in ("fewer passes", "two hints"):
        for tag, v in out[part]["mean"].items():
            print(f"{tag:22s}", {k: round(x, 4) for k, x in v.items()})
        for f, v in out[part]["intervals"].items():
            print(f, {n: [round(x, 3) for x in (d["difference"], d["low"], d["high"])] for n, d in v.items()})
    print("two hints better than one in", out["two hints"]["better in"], "of", out["two hints"]["cases"])
    (cfg.RUNS / "summary_gap.json").write_text(json.dumps(out))
    print("SUMMARY_GAP_DONE", flush=True)


if __name__ == "__main__":
    main()
