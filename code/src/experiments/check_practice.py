# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Teaches and tests the hint check on public findings only.

Genuine hints are practised next to four kinds of bad hint: a real hint for another finding under a false
name, scrambled values, random labels, and reversed values. Every bad hint claims the same confidence as the
genuine one, so confidence cannot give it away. Results are scored leaving out the finding that is named.
"""
import json
import pickle

import numpy as np

from experiments import settings as cfg
from experiments.data import load_table, split
from experiments.main_exchange import scrambled
from experiments.metrics import auroc
from experiments.phase0_whole import practice_whole
from salsa.check import Checker
from salsa.hint import MIN_GROUP, build, expected_hits
from salsa.reader import best_fits, match_whole

HARMFUL = 0.1  # a false hint counts as harmful when it finds the named finding this much worse (AUROC)


def reversed_values(hint):
    """The same hint with every difference turned around."""
    def turned(part):
        return {"expected_effect": {k: -v for k, v in part["expected_effect"].items()},
                **{name: {k: [-v for v in row] for k, row in part[name].items()} for name in ("evidence", "looks")}}
    return {**hint, **turned(hint), "opinion": turned(hint["opinion"])}


def quality(scores, y):
    """How well plain matching finds the named finding. Uses labels, only to describe the test hints."""
    return auroc(y, (scores["whole"] / scores["whole"].std() + scores["opinion"] / scores["opinion"].std()).cpu().numpy())


def confirmed(scores, y, looks=Checker.LOOKS):
    """The local expert's part: how many of the best fitting images really show the named finding."""
    return int(y[best_fits(scores, looks)].sum())


def renamed(hint, name):
    return {**hint, "class": {**hint["class"], "label": name}}


def test_hints(sender, labels, name, contents, rng):
    """Good and bad hints for one name, as (kind, real content, hint)."""
    y = labels[name]
    tests = [("genuine", name, build(sender, y, name, "a", label=name))]
    for _ in range(3):
        rows = np.flatnonzero(rng.random(len(y)) < 0.5)
        if y[rows].sum() >= 20:
            tests.append(("genuine", name, build(sender, y, name, "a", label=name, rows=rows)))
    tests += [("false name", o, renamed(build(sender, labels[o], o, "a", label=o), name)) for o in contents
              if o != name and labels[o].sum() >= MIN_GROUP]  # a hospital with fewer cases cannot build the hint
    tests += [("scrambled", name, scrambled(tests[0][2], k)) for k in range(2)]
    tests += [("random labels", name, build(sender, rng.permutation(y), name, "a", label=name)) for _ in range(2)]
    tests.append(("reversed", name, reversed_values(tests[0][2])))
    return tests


def trial(checker, sender, receiver, labels_s, labels_r, name, contents, known, rng):
    """One round of good and bad hints for one name. Returns one row per hint."""
    claimed = expected_hits(sender, labels_s[name], name, "a")  # every bad hint makes the same claim as the genuine one
    tests = test_hints(sender, labels_s, name, contents, rng)
    out = []
    for kind, content, hint in tests:
        scores = match_whole(receiver, hint)
        row = {"name": name, "kind": kind, "content": content, "quality": quality(scores, labels_r[name]),
               "yes": confirmed(scores, labels_r[name]), "claimed": claimed,
               **checker.look(receiver, hint, scores, known)}
        out.append(row)
        if kind == "false name" and content in known:  # also the harder case: the receiver does not know the real pattern
            less = {k: v for k, v in known.items() if k != content}
            out.append({**row, "kind": "false name, unknown pattern", **checker.look(receiver, hint, scores, less)})
    for row in out:
        row["harm"] = out[0]["quality"] - row["quality"]
    return out


def practice(checker):
    table = load_table()
    public = split(table, 0)["public"]
    labels, cases = {f: table[f].to_numpy() for f in cfg.PUBLIC_FINDINGS}, []
    for fold, hidden, sender, receiver, sr, rr in practice_whole(table, public):
        known = {f: build(receiver, labels[f][rr], f, "b", label=f) for f in cfg.PUBLIC_FINDINGS}
        for name in hidden:
            others = {f: h for f, h in known.items() if f != name}
            cases += trial(checker, sender, receiver, {f: v[sr] for f, v in labels.items()},
                           {f: v[rr] for f, v in labels.items()}, name, cfg.PUBLIC_FINDINGS, others, np.random.default_rng(fold))
    return cases


def decide(checker, cases):
    """Adds the checker's answer to each case, before and after the expert's look at doubtful hints."""
    for c in cases:
        c["answer"], c["reason"] = checker(c)
        c["after look"] = checker.after_look(c["yes"], c["claimed"]) if c["answer"] == "in doubt" else c["answer"]


def fit(cases):
    kinds = np.array([c["kind"] for c in cases])
    return Checker().fit(cases, kinds == "genuine", np.char.startswith(kinds, "false name") | (kinds == "reversed"),
                         [c["yes"] for c in cases], [c["claimed"] for c in cases])


def report(cases):
    """Share of each kind of hint that gets each answer."""
    out = {}
    for kind in dict.fromkeys(c["kind"] for c in cases):
        rows = [c for c in cases if c["kind"] == kind]
        out[kind] = {"hints": len(rows)} | {a: float(np.mean([c["answer"] == a for c in rows]))
                                            for a in ("accept", "in doubt", "reject")}
        out[kind]["accepted after a look"] = float(np.mean([c["after look"] == "accept" for c in rows]))
        if kind.startswith("false"):
            bad = [c for c in rows if c["harm"] > HARMFUL]
            out[kind] |= {"harmful": len(bad), "harmful accepted": float(np.mean([c["answer"] == "accept" for c in bad])),
                          "harmful accepted after a look": float(np.mean([c["after look"] == "accept" for c in bad]))}
        print(kind, {k: round(v, 3) for k, v in out[kind].items()}, flush=True)
    return out


def main():
    cases = practice(Checker())
    for name in cfg.PUBLIC_FINDINGS:
        part = fit([c for c in cases if name not in (c["name"], c["content"])])
        decide(part, [c for c in cases if c["name"] == name])
    out = {"left out": report(cases), "cases": cases}
    checker = fit(cases)
    print("limits: agreement", np.round(checker.agreement_limit, 3).tolist(), "name", round(checker.low, 3), round(checker.high, 3),
          "share of the claim", round(checker.share, 1), "at least", checker.floor, "weights", dict(zip(Checker.NAMES, checker.model.coef_[0].round(2).tolist())), flush=True)
    with open(cfg.CACHE / "checker.pkl", "wb") as f:
        pickle.dump(checker, f)
    (cfg.RUNS / "check_practice.json").write_text(json.dumps(out, default=float))
    print("CHECK_PRACTICE_DONE", flush=True)


if __name__ == "__main__":
    main()
