# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Teaches the rule for hospitals of different health systems, on the practice hints of gap_practice.

Practice results leave out the finding that is named, and for an outside hospital every number from that hospital.
"""
import json
import pickle
from itertools import permutations
from multiprocessing import Pool

import numpy as np

from experiments import settings as cfg
from experiments.confirm_practice import ORDERS
from experiments.gap import PARTS
from experiments.outside import SETS
from salsa.confirm import GapConfirmer, Receiver, SecondHospital, gap, guarded, most_spoiled, placed, settled, settled_by_third

STORE = cfg.ROOT / "raw" / "gap"
WRONG = ("false name", "false name, unknown pattern", "scrambled", "random labels")
WHOLE, OPINION = PARTS.index("whole"), PARTS.index("opinion")


def joined(parts):
    """One score for each image from the parts of a hint, as in `salsa.confirm.fit_score`, placed by rank."""
    return placed(sum(parts[k] / max(parts[k].std(), 1e-9) for k in (WHOLE, OPINION)))


def second_hospital(own_path, at_path):
    saved, own = np.load(own_path), {}
    for key in saved.files:
        if key.startswith("y|"):
            f = key[2:]
            part, raw = saved[f"part|{f}"], saved[f"apart|{f}"]
            apart = np.zeros(raw.shape[1])
            for k in np.unique(part):
                apart[part == k] = joined(raw[:, part == k])
            own[f] = {"y": saved[key], "apart": apart, "halves": [joined(h) for h in saved[f"halves|{f}"]]}
    scores = {k: joined(v) for k, v in np.load(at_path).items()}
    return SecondHospital(own, {k[6:]: v for k, v in scores.items() if k.startswith("known|")}), scores


def receiver(scores, second):
    own = {k.split("|")[1]: v for k, v in scores.items() if k.startswith(f"{second}|")}
    return Receiver(own, {k[6:]: v for k, v in scores.items() if k.startswith("known|")})


def numbers(hospital, there, side, here, about):
    """Both voices for every hint, with the gap. One row per hint, and one more for a false name whose real pattern the
    receiver does not know."""
    rows, gaps = [], {}
    for key in there:
        parts = key.split("|")
        if parts[0] == "known" or parts[0] not in hospital.own:
            continue
        name, kind, content, number = parts
        for unknown in ([False, True] if kind == "false name" and content in side.known else [False]):
            without = (content,) if unknown else ()
            if (name, without) not in gaps:
                gaps[name, without] = gap(hospital, side, name, without)
            shares, likes = gaps[name, without]
            steady = hospital.steady(name, without)
            share, other = hospital.voice(there[key], name, without)
            like, near = side.voice(here[key], name, steady, without)
            row = {**about, "name": name, "kind": WRONG[1] if unknown else kind, "content": content, "number": number,
                   "first": [share, shares, other], "second": [like, likes, near], "steady": steady}
            if kind == "false name" and content in side.second:  # the second hospital sends the same wrong pattern
                row["partner"] = [side.voice(here[key], name, steady, without, side.second[content])[0], likes, near]
            rows.append(row)
    return rows


def practice(job):
    fold, r, third = job
    here, rows = {k: joined(v) for k, v in np.load(STORE / f"at_{fold}_{r}_receiver.npz").items()}, []
    for n in (third, *SETS):
        hospital, there = second_hospital(STORE / f"own_{fold}_{n}.npz", STORE / f"at_{fold}_{r}_{n}.npz")
        rows += numbers(hospital, there, receiver(here, n), here, {"fold": fold, "receiver": r, "place": "one source" if n == third else n})
    return rows


def seen_by_receiver(row, guard, spoil=False, part="second"):
    """The receiver's numbers for one hint. guard: the version that a dishonest second hospital cannot spoil."""
    return (most_spoiled if spoil else guarded)(row[part], row["steady"]) if guard else row[part]


def teach(rows, guard=False):
    """Every place counts equally, and in it the genuine and the wrong hints count equally."""
    rows = [r for r in rows if r["kind"] != "reversed"]
    good, place = np.array([r["kind"] == "genuine" for r in rows]), np.array([r["place"] for r in rows])
    weight = np.zeros(len(rows))
    for p in np.unique(place):
        for q in (good, ~good):
            weight[(place == p) & q] = 100 / max(((place == p) & q).sum(), 1)
    return GapConfirmer().fit([r["first"] for r in rows], [seen_by_receiver(r, guard) for r in rows], good, weight,
                              spoiled=[seen_by_receiver(r, True, True) for r in rows] if guard else None)


def shares(rows, answers):
    """Share of genuine hints, wrong hints and the hardest wrong hints that get each answer."""
    out = {}
    for group, kinds in (("genuine", ("genuine",)), ("wrong", WRONG), ("hardest", WRONG[1:2])):
        got = [a for r, a in zip(rows, answers) if r["kind"] in kinds and a is not None]
        out[group] = {"hints": len(got)} | {a: float(np.mean([g == a for g in got])) if got else None for a in ("accept", "in doubt", "reject")}
    return out


def third_hospital(rows, voices, places):
    """Asks the hospitals of `places` in turn, in every order of two. Returns rows and answers, one per order."""
    by, out, answers = {}, [], []
    for r, v in zip(rows, voices):
        if r["place"] in places:
            by.setdefault((r.get("fold"), r.get("seed"), r["receiver"], r.get("sender"), r["name"], r["kind"], r["content"], r["number"]), {})[r["place"]] = r, v
    for seen in by.values():
        for a, b in permutations(seen, 2):
            first = settled(seen[a][1])
            out.append(seen[a][0])
            answers.append(settled_by_third(seen[a][1], seen[b][1]) if first == "in doubt" else first)
    return out, answers


def run(rows, guard):
    voices, tricked = [None] * len(rows), [None] * len(rows)
    for place, name in {(r["place"], r["name"]) for r in rows}:
        rule = teach([r for r in rows if r["name"] != name and (r["place"] != place or place == "one source")], guard)
        for k, r in enumerate(rows):
            if (r["place"], r["name"]) == (place, name):
                voices[k] = rule.voices(r["first"], seen_by_receiver(r, guard))
                tricked[k] = rule.voices(r["first"], seen_by_receiver(r, guard, True))[1] if guard else None
    out = {"rows": rows, "voices": voices, "results": {}}
    for title, places in (("one source", ["one source"]), ("outside", SETS), *((s, [s]) for s in SETS)):
        use = [k for k, r in enumerate(rows) if r["place"] in places]
        part = [rows[k] for k in use]
        out["results"][title] = shares(part, [settled(voices[k]) for k in use])
        out["results"][f"{title}, always yes"] = shares(part, [settled((1, voices[k][1])) for k in use])
        if guard:
            out["results"][f"{title}, always yes, gap spoiled"] = shares(part, [settled((1, tricked[k])) for k in use])
    out["results"]["outside, third hospital"] = shares(*third_hospital(rows, voices, SETS))
    for f in sorted({r["name"] for r in rows}):
        for p in ("one source", *SETS):
            use = [k for k, r in enumerate(rows) if (r["place"], r["name"]) == (p, f)]
            if use:
                out["results"][f"{f}, {p}"] = shares([rows[k] for k in use], [settled(voices[k]) for k in use])
    for title, v in out["results"].items():
        print(f"{title:34s}", {g: {a: x if a == "hints" else None if x is None else round(x, 3) for a, x in c.items()} for g, c in v.items()}, flush=True)
    rule = teach(rows, guard)
    out["limits"] = {"yes": rule.yes, "no": rule.no, "weights": [m.coef_[0].tolist() for _, _, m in rule.models]}
    print("limits", out["limits"])
    return rule, out


def main():
    """Two versions: without and with the safeguard."""
    with Pool(6) as pool:
        rows = [r for part in pool.map(practice, [(f, r, c) for f in range(4) for _, r, c in ORDERS], chunksize=1) for r in part]
    for guard, end in ((False, ""), (True, "_guarded")):
        rule, out = run(rows, guard)
        with open(cfg.CACHE / f"gap_confirmer{end}.pkl", "wb") as f:
            pickle.dump(rule, f)
        (cfg.RUNS / f"gap_practice{end}.json").write_text(json.dumps(out, default=float))
    print("GAP_FIT_DONE", flush=True)


if __name__ == "__main__":
    main()
