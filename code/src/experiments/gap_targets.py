# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Hospitals of different health systems confirm hints for the three target findings.

Three unused splits give the senders and receivers. The second hospital is the third node (one source) or one of the
three outside hospitals, with its own labels. The receiver has none for the finding. The rule comes from gap_fit and was
taught on public findings only.

  gap_targets measure 9 10 11    how well each image fits each hint, kept on the GPU node only
  gap_targets decide 9 10 11     the answers. Only summary numbers are written
  gap_targets guarded 12 13 14   the same with the safeguard
"""
import json
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import torch

from experiments import settings as cfg
from experiments.check_practice import test_hints
from experiments.check_targets import own_view, public_patterns
from experiments.common import World, transfers
from experiments.confirm_outside import outside_view
from experiments.gap import MIN_CASES, prepare, public_labels, read
from experiments.gap_fit import STORE, joined, numbers, receiver, second_hospital, seen_by_receiver, shares, third_hospital
from experiments.gap_practice import flat
from experiments.outside import SETS
from salsa.confirm import USUAL_LIKENESS, WEIGHT, rule_for, settled, settled_by_third
from salsa.hint import build


def enough(labels):
    return {f: v for f, v in labels.items() if np.nansum(v) >= MIN_CASES}


def measure(seed):
    world = World(seed, whole=True)
    world.images = None  # only the finished fields are needed here
    torch.cuda.empty_cache()
    patterns = public_patterns(world)
    labels = {n: {f: world.labels(f, world.rows[n]).astype(float) for f in cfg.FINDINGS} for n in cfg.NODES}
    views, own = {n: own_view(world, n) for n in cfg.NODES}, {}
    world.views.clear()
    for n in SETS:
        views[n], truth = outside_view(n, world.ridge)
        own[n] = prepare(views[n], {**enough(truth), **public_labels(n)}, n)
    for n in cfg.NODES:
        own[n] = prepare(views[n], enough(labels[n]), n)
    for n, o in own.items():
        np.savez(STORE / f"own_{seed}s_{n}.npz", **flat(o))
    print(seed, {n: {f: round(float(np.nansum(v["y"]))) for f, v in o.items()} for n, o in own.items()}, flush=True)
    for s, r, finding in transfers():
        third, mine = next(n for n in cfg.NODES if n not in (s, r)), cfg.NODE_FINDING[r]
        hints = {f"known|{f}": h for f, h in {**patterns, mine: build(views[r], labels[r][mine], mine, r, label=mine)}.items()}
        hints |= {f"{finding}|{kind}|{content}|{k}": h for k, (kind, content, h) in
                  enumerate(test_hints(views[s], labels[s], finding, cfg.FINDINGS, np.random.default_rng(seed)))}
        places = [n for n in (third, *SETS) if finding in own[n]]
        here = {**hints, **{f"{n}|{f}": o["hint"] for n in places for f, o in own[n].items()}}
        np.savez(STORE / f"at_{seed}s_{s}{r}_receiver.npz", **{k: read(views[r], h) for k, h in here.items()})
        for n in places:
            np.savez(STORE / f"at_{seed}s_{s}{r}_{n}.npz", **{k: read(views[n], h) for k, h in hints.items()})
        sizes = [len(json.dumps(h, separators=(",", ":"))) for h in [hints[f"{finding}|genuine|{finding}|0"], *(o["hint"] for o in own[places[-1]].values())]]
        print(seed, s, r, finding, places, "bytes of a hint", sizes[0], "of the hints for the gap", sum(sizes[1:]), flush=True)
    print(f"GAP_MEASURED_{seed}", flush=True)


def answers(job):
    seed, s, r = job
    third = next(n for n in cfg.NODES if n not in (s, r))
    here, rows = {k: joined(v) for k, v in np.load(STORE / f"at_{seed}s_{s}{r}_receiver.npz").items()}, []
    for n in (third, *SETS):
        if (STORE / f"at_{seed}s_{s}{r}_{n}.npz").exists():
            hospital, there = second_hospital(STORE / f"own_{seed}s_{n}.npz", STORE / f"at_{seed}s_{s}{r}_{n}.npz")
            rows += numbers(hospital, there, receiver(here, n), here,
                            {"seed": seed, "sender": s, "receiver": r, "place": "one source" if n == third else n,
                             "shared": len([f for f in hospital.own if f in hospital.known])})
    return rows


def spoiled(row, guard):
    """The receiver's numbers after the best a dishonest hospital can do to the gap: its hints for the shared findings are worthless, and it claims
    that its own hint is as unsteady as the rule allows for."""
    if guard:
        return seen_by_receiver(row, True, True)
    like, _, near = row["second"]
    lowest = USUAL_LIKENESS * WEIGHT / (row["shared"] + WEIGHT)
    return [like * max(row["steady"], 0.5) ** 0.5 / 0.5 ** 0.5, lowest, near]


def decide(seeds, guard=False):
    end = "_guarded" if guard else ""
    with open(cfg.CACHE / f"gap_confirmer{end}.pkl", "rb") as f:
        rule = pickle.load(f)
    with Pool(6) as pool:
        rows = [r for part in pool.map(answers, [(k, s, r) for k in seeds for s, r, _ in transfers()], chunksize=1) for r in part]
    voices = [rule.voices(r["first"], seen_by_receiver(r, guard)) for r in rows]
    tricked = [rule.voices(r["first"], spoiled(r, guard))[1] for r in rows]
    partner = [rule.voices(r["first"], seen_by_receiver(r, guard, part="partner"))[1] if "partner" in r else None for r in rows]
    out = {"rows": rows, "voices": voices, "results": {}}
    groups = [("one source", ["one source"]), ("outside", SETS), *((s, [s]) for s in SETS)]
    groups += [(f"{f}, {p[0] if len(p) == 1 else 'outside'}", p) for f in cfg.TARGETS for p in (["one source"], SETS, *([s] for s in SETS))]
    for title, places in groups:
        use = [k for k, r in enumerate(rows) if r["place"] in places and (", " not in title or title.startswith(r["name"]))]
        if not use:
            continue
        part, seconds = [rows[k] for k in use], {
            "honest": [settled(voices[k]) for k in use],
            "always yes": [settled((1, voices[k][1])) for k in use],
            "always yes, gap spoiled": [settled((1, tricked[k])) for k in use],
            "always no": [settled((-1, voices[k][1])) for k in use],
            "partner in the mistake": [None if partner[k] is None else settled((1, partner[k])) for k in use]}
        for second, got in seconds.items():
            out["results"][f"{title}|{second}"] = shares(part, got)
    out["results"]["outside|third hospital"] = shares(*third_hospital(rows, voices, SETS))
    # one dishonest hospital among two: it says yes to everything, the other one is honest
    liar = [(1, t) for t in tricked]
    by = {}
    for k in [k for k, r in enumerate(rows) if r["place"] in SETS]:
        r = rows[k]
        by.setdefault((r["seed"], r["sender"], r["receiver"], r["kind"], r["content"], r["number"]), []).append(k)
    pairs = [(a, b) for ks in by.values() for a in ks for b in ks if a != b]
    out["results"]["outside|third hospital, one always yes"] = shares(
        [rows[a] for a, _ in pairs], [settled(liar[a]) if settled(liar[a]) != "in doubt" else settled_by_third(liar[a], voices[b]) for a, b in pairs])
    out["results"]["outside|third hospital, one a partner"] = shares(
        [rows[a] for a, _ in pairs], [None if partner[a] is None else settled((1, partner[a])) if settled((1, partner[a])) != "in doubt"
                                      else settled_by_third((1, partner[a]), voices[b]) for a, b in pairs])
    out["rule by the gap"], out["passed by mistake"] = {}, {}
    for r in rows:
        key = f"{r['place']}: {rule_for(r['second'][1])}"
        out["rule by the gap"][key] = out["rule by the gap"].get(key, 0) + 1
    for r, v in zip(rows, voices):
        if r["kind"] not in ("genuine", "reversed") and settled(v) == "accept":
            key = f"{r['content']} sent as {r['name']}, {r['kind']}, {r['place']}"
            out["passed by mistake"][key] = out["passed by mistake"].get(key, 0) + 1
    for title, v in out["results"].items():
        print(f"{title:42s}", {g: {a: x if a == "hints" else None if x is None else round(x, 3) for a, x in c.items()} for g, c in v.items()}, flush=True)
    print(out["rule by the gap"], out["passed by mistake"])
    (cfg.RUNS / f"gap_targets{end}.json").write_text(json.dumps(out, default=float))
    print("GAP_TARGETS_DONE", flush=True)


if __name__ == "__main__":
    chosen = [int(a) for a in sys.argv[2:]] or (cfg.SET4_SEEDS if sys.argv[1] == "guarded" else cfg.SET3_SEEDS)
    if sys.argv[1] == "measure":
        for number in chosen:
            measure(number)
    else:
        decide(chosen, sys.argv[1] == "guarded")
