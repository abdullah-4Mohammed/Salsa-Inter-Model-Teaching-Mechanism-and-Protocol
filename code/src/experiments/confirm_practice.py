# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Teaches and tests the second hospital's confirmation on public findings only.

The public patients are divided into three parts: sender, receiver and second hospital. The first check is the hint
test of check_practice. Results are scored leaving out the finding that is named.
"""
import json
import pickle

import numpy as np
import torch

from experiments import settings as cfg
from experiments.check_practice import fit as fit_checker
from experiments.check_practice import quality, renamed, test_hints
from experiments.data import load_table, split
from experiments.phase0_eyes import look_fields
from experiments.phase0_networks import FOLDS
from experiments.phase0_reader import fields
from experiments.phase0_whole import RIDGE
from salsa.confirm import Confirmer, closeness, compare, own_skill, steadiness, try_out
from salsa.hint import MIN_GROUP, View, build
from salsa.reader import match_whole

ORDERS = [("a", "b", "c"), ("b", "c", "a"), ("c", "a", "b")]
SECONDS = ["honest", "weak", "always yes", "always no", "partner in the mistake"]
WEAK = 60  # positive records of the weak second hospital
MISSED = 0.2  # share of them that nobody marked


def thirds(table, rows):
    """Three parts that share no patient."""
    patients = table["patient"].to_numpy()[rows]
    unique = np.unique(patients)
    place = np.random.default_rng(12).permutation(len(unique)) % 3
    part = place[np.searchsorted(unique, patients)]
    return {n: rows[part == k] for k, n in enumerate("abc")}


def weaken(view, y, rng):
    """A small second hospital with the same mix of patients, in which some positive records are not marked."""
    pos = np.flatnonzero(y > 0.5)
    if len(pos) <= WEAK:
        rows = np.arange(len(y))
    else:
        rows = np.sort(np.concatenate([rng.choice(pos, WEAK, replace=False),
                                       rng.choice(np.flatnonzero(y <= 0.5), int((y <= 0.5).sum() * WEAK / len(pos)), replace=False)]))
    marked = np.array(y[rows], float)
    marked[rng.choice(np.flatnonzero(marked > 0.5), int(MISSED * (marked > 0.5).sum()), replace=False)] = 0
    return view.part(torch.as_tensor(rows, device=view.scalars.device)), marked


def confirm_trial(checker, sender, receiver, second, labels_s, labels_r, labels_c, name, contents, known, rng):
    """All first hints for one name, each with the answers of the second hospitals. One row per hint."""
    y2, seconds = labels_c[name], {}
    small, y_small = weaken(second, y2, rng)
    for kind, view, y in (("honest", second, y2), ("weak", small, y_small)):
        seconds[kind] = {"view": view, "y": y, "reached": own_skill(view, y, name, "c"), "hint": build(view, y, name, "c", label=name),
                         "steady": steadiness(view, y, name, "c")}
        seconds[kind]["scores"] = match_whole(receiver, seconds[kind]["hint"])
    out, others = [], {n: match_whole(receiver, h) for n, h in known.items() if n != name}
    usual = {kind: {n: compare(receiver, s["scores"], v) for n, v in others.items()} for kind, s in seconds.items()}
    for kind, content, hint in test_hints(sender, labels_s, name, contents, rng):
        scores = match_whole(receiver, hint)
        row = {"name": name, "kind": kind, "content": content, "quality": quality(scores, labels_r[name])}
        for n, s in seconds.items():
            row[n] = [try_out(s["view"], s["y"], hint, s["reached"]), compare(receiver, scores, s["scores"])]
        if kind == "false name" and content in labels_c and labels_c[content].sum() >= MIN_GROUP:
            same = renamed(build(second, labels_c[content], content, "c", label=content), name)
            row["partner in the mistake"] = [1.0, compare(receiver, scores, match_whole(receiver, same))]
        row["steady"] = {n: s["steady"] for n, s in seconds.items()}
        near = {n: compare(receiver, scores, v) for n, v in others.items()}
        row["others"], row["usual"] = near, usual
        row |= checker.look(receiver, hint, scores, known)
        out.append(row)
        if kind == "false name" and content in known:
            less = {k: v for k, v in known.items() if k != content}
            out.append({**row, "kind": "false name, unknown pattern", **checker.look(receiver, hint, scores, less),
                        "others": {n: v for n, v in near.items() if n != content}})
    for row in out:
        row["harm"] = out[0]["quality"] - row["quality"]
        row["always yes"], row["always no"] = [1.0, row["honest"][1]], [0.0, row["honest"][1]]
    return out


def answer(case, second):
    """The two answers for one hint: the second hospital's share, and what the receiver finds itself."""
    share, alike = case[second]
    kind = "weak" if second == "weak" else "honest"
    return share, closeness(alike, case["steady"][kind], case["others"], case["usual"][kind])


ASK = ("nobody", "doubt", "every")


def settle(checker, confirmer, case, second, ask):
    """The final answer without any person. ask: 'nobody' is the hint test alone, 'doubt' asks a
    second hospital for doubtful hints only, and 'every' lets the second hospital's confirmation decide on every hint."""
    first = checker(case)[0]
    if ask == "nobody" or (ask == "doubt" and first != "in doubt"):
        return first
    return confirmer(*answer(case, second))


def report(cases, answers, title):
    print("==", title, flush=True)
    out = {}
    for kind in dict.fromkeys(c["kind"] for c in cases):
        got = [a for c, a in zip(cases, answers) if c["kind"] == kind and a is not None]
        if got:
            out[kind] = {"hints": len(got)} | {a: float(np.mean([g == a for g in got])) for a in ("accept", "in doubt", "reject")}
            print(f"  {kind:30s}", {k: round(v, 3) for k, v in out[kind].items()}, flush=True)
    return out


def collect(checkers):
    table = load_table()
    public = split(table, 0)["public"]
    parts, where = thirds(table, public), {r: k for k, r in enumerate(public)}
    labels, cases = {f: table[f].to_numpy() for f in cfg.PUBLIC_FINDINGS}, []
    for fold, hidden in enumerate(FOLDS):
        evidence = np.load(cfg.CACHE / f"evidence_fold{fold}.npy", mmap_mode="r")
        seen = [f for f in cfg.PUBLIC_FINDINGS if f not in hidden]
        views = {n: View.of(*fields(r, evidence[[where[i] for i in r]], seen), ridge=RIDGE, **look_fields(r)) for n, r in parts.items()}
        by = {n: {f: v[r] for f, v in labels.items()} for n, r in parts.items()}
        for s, r, c in ORDERS:
            usable = [f for f in cfg.PUBLIC_FINDINGS if min(by[n][f].sum() for n in parts) >= 2 * MIN_GROUP]
            known = {f: build(views[r], by[r][f], f, "b", label=f) for f in usable}
            for name in [f for f in hidden if f in usable]:
                rows = confirm_trial(checkers[name], views[s], views[r], views[c], by[s], by[r], by[c], name, usable,
                                     {f: h for f, h in known.items() if f != name}, np.random.default_rng(fold))
                cases += [{**row, "receiver": r} for row in rows]
                print(fold, s, r, c, name, len(rows), "genuine", rows[0]["honest"], rows[0]["weak"], flush=True)
        del views
        torch.cuda.empty_cache()
    return cases


def main():
    before = json.loads((cfg.RUNS / "check_practice.json").read_text())["cases"]
    checkers = {f: fit_checker([c for c in before if f not in (c["name"], c["content"])]) for f in cfg.PUBLIC_FINDINGS}
    path = cfg.RUNS / "confirm_cases.json"  # the measured hints; the limits are learned from them below
    if not path.exists():
        path.write_text(json.dumps(collect(checkers), default=float))
    cases = json.loads(path.read_text())
    good = np.array([c["kind"] == "genuine" for c in cases])

    def learned(use):
        both = [answer(cases[k], "honest") for k in use]
        return Confirmer().fit([b[0] for b in both], [b[1] for b in both], good[use])
    out = {}
    for second in SECONDS:
        for ask in ASK:
            answers = [None] * len(cases)
            for name in {c["name"] for c in cases}:
                part = learned(np.flatnonzero([c["name"] != name for c in cases]))
                for k, c in enumerate(cases):
                    if c["name"] == name and second in c:
                        answers[k] = settle(checkers[name], part, c, second, ask)
            out[f"{second}|{ask}"] = report(cases, answers, f"{second}, asks {ask}")
    final = learned(np.arange(len(cases)))
    print("limits: share", round(final.share, 3), "alike", round(final.alike, 3), "lead", round(final.lead, 3), flush=True)
    with open(cfg.CACHE / "confirmer.pkl", "wb") as f:
        pickle.dump(final, f)
    (cfg.RUNS / "confirm_practice.json").write_text(json.dumps({"left out": out, "limits": [final.share, final.alike, final.lead]}, default=float))
    print("CONFIRM_PRACTICE_DONE", flush=True)


if __name__ == "__main__":
    main()
