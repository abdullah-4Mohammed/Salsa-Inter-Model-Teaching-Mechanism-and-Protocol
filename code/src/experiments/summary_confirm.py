# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Every method on the second set of splits, next to the stored hint after more public training.

Same tables and same rules as summary_whole, which holds the first set.
"""
import json
import pickle

import numpy as np

from experiments import settings as cfg
from experiments.common import transfers
from experiments.confirm_practice import settle
from experiments.data import load_table
from experiments.main_whole import chosen_share
from experiments.metrics import compare, full
from experiments.summary_whole import SHOWN, average, collect, ranks

WRONG = ("false name", "false name, unknown pattern", "scrambled", "random labels")
DISTIL = ["distil_2_each", "distil_6_together", "distil_5_each", "distil_copy"]  # 6, 6, 15 and 30 passes for three findings


def rounds():
    """The stored hint alone, by the number of passes over the public images."""
    out = {}
    for number, row in json.loads((cfg.RUNS / "rounds.json").read_text()).items():
        cases = json.loads(((cfg.RUNS if number == "1" else cfg.RUNS / f"round{number}") / "round_test.json").read_text())
        out[number] = {**row, "test": {k: float(np.mean([c[k] for c in cases])) for k in SHOWN},
                       "by_finding": {f: float(np.mean([c["auroc"] for c in cases if c["finding"] == f])) for f in cfg.TARGETS}}
    return out


def fewer_passes(table, share, seeds=cfg.SET2_SEEDS):
    """Distillation with less training on the public images, next to Salsa on the same splits."""
    patients, cells, limits = table["patient"].to_numpy(), {}, {}
    for seed in seeds:
        z = {}
        for name in ("main", "trained", "whole", "passes"):
            z.update(np.load(cfg.RUNS / f"{name}_seed{seed}.npz"))
        for s, r, finding in transfers():
            key, y = f"{s}>{r}", table[finding].to_numpy()[z["rows"]]
            scores = {tag: z[f"{tag}|{key}"] for tag in DISTIL + ["whole_hint"]}
            scores["salsa_full"] = share * ranks(z[f"whole_copy|{key}"]) + (1 - share) * ranks(z[f"whole_hint|{key}"])
            for tag, v in scores.items():
                cells.setdefault(tag, []).append({"finding": finding, **full(y, v, 0.05)})
            pairs = [(a, d) for a in ("salsa_full", "whole_hint") for d in DISTIL]
            limits.setdefault(finding, []).append(compare(y, scores, patients[z["rows"]], pairs, times=300))
    return {"mean": {t: {k: float(np.mean([c[k] for c in v])) for k in SHOWN} for t, v in cells.items()},
            "by_finding": {t: {f: float(np.mean([c["auroc"] for c in v if c["finding"] == f])) for f in cfg.TARGETS} for t, v in cells.items()},
            "intervals": {f: {n: average([d[n] for d in v]) for n in v[0] if "minus" in n} for f, v in limits.items()}}


def answers():
    """The final answers for genuine and for wrong hints, per finding, per outside hospital and by what was sent."""
    with open(cfg.CACHE / "checker.pkl", "rb") as f:
        checker = pickle.load(f)
    with open(cfg.CACHE / "confirmer.pkl", "rb") as f:
        confirmer = pickle.load(f)
    out = {}
    for test in ("confirm_targets", "confirm_outside"):
        for case in json.loads((cfg.RUNS / f"{test}.json").read_text())["cases"]:
            if case["kind"] != "genuine" and case["kind"] not in WRONG:
                continue
            place = f"{case['set']}, {case['role']}" if "set" in case else "main hospitals"
            for second in ("honest", "weak"):
                kind = "genuine" if case["kind"] == "genuine" else "wrong"
                cell = out.setdefault(f"{place}|{second}", {}).setdefault(case["name"], {}).setdefault(kind, {"accept": 0, "in doubt": 0, "reject": 0})
                got = settle(checker, confirmer, case, second, "every")
                cell[got] += 1
                if kind == "wrong" and got == "accept":
                    sent = out[f"{place}|{second}"].setdefault("accepted by mistake", {})
                    key = f"{case['content']} sent as {case['name']}, {case['kind']}"
                    sent[key] = sent.get(key, 0) + 1
    return out


def main():
    table, share = load_table(), chosen_share()
    out = {"second set": collect(cfg.SET2_SEEDS, table, share), "rounds": rounds(), "answers": answers(),
           "fewer passes": fewer_passes(table, share)}
    for m, v in sorted(out["second set"]["mean"].items(), key=lambda kv: -kv[1]["auroc"]):
        print(f"{m:22s}", {k: round(v[k], 3) for k in SHOWN})
    for number, row in out["rounds"].items():
        print("passes", row["passes"], "practice", round(row["average"], 4), "test", {k: round(v, 4) for k, v in (row["test"] | row["by_finding"]).items()})
    for tag, v in out["fewer passes"]["mean"].items():
        print(f"{tag:22s}", {k: round(x, 4) for k, x in v.items()}, {f: round(x, 3) for f, x in out["fewer passes"]["by_finding"][tag].items()})
    for f, v in out["fewer passes"]["intervals"].items():
        print(f, {n: [round(x, 3) for x in (d["difference"], d["low"], d["high"])] for n, d in v.items()})
    for place, by in out["answers"].items():
        print(place, by)
    (cfg.RUNS / "summary_confirm.json").write_text(json.dumps(out))
    print("SUMMARY_CONFIRM_DONE", flush=True)


if __name__ == "__main__":
    main()
