# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Tests of the mechanism on the hint itself: elements, guidance, confidence, senders, null fields, groups.

No task model is trained here, so every test is quick and runs on all six transfers.
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from experiments import settings as cfg
from experiments.common import World, transfers
from experiments.main_exchange import scrambled
from experiments.metrics import auroc
from experiments.phase0_reader import fit_reader, practice_tasks
from salsa.anatomy import MASK_SIZE, unpack
from salsa.grouping import PURITY_BANDS, fill_group
from salsa.hint import LEVELS, STEP, View, build, measure_confidence
from salsa.manifest import GRID, lung_frame
from salsa.protocol import combine_confidence, winning_cluster
from salsa.reader import SCORES, match

ALL = ["manifests", "localisation", "evidence", "expected_effect", "distinguishing"]


def coarser(step):
    """Rounds hint values more roughly than the protocol does."""
    def change(hint):
        def r(v):
            return int(np.clip(round(v / step) * step, -LEVELS, LEVELS))
        h = json.loads(json.dumps(hint))
        h["evidence"] = {k: [r(v) for v in row] for k, row in h["evidence"].items()}
        h["expected_effect"] = {k: r(v) for k, v in h["expected_effect"].items()}
        h["distinguishing"]["values"] = {k: r(v) for k, v in h["distinguishing"]["values"].items()}
        h["manifests"] = [{k: r(v) for k, v in m.items()} for m in h["manifests"]]
        return h
    return change


def test_auc(world, receiver, hint, finding, reader=None, use=None):
    n = len(world.rows[receiver])
    scores = {k: v[n:] for k, v in match(world.view(receiver), hint, use).items()}
    return auroc(world.labels(finding, world.rows["test"]), (reader or world.reader)(scores, hint))


def elements(world, hints):
    """Each element removed or alone, rougher rounding, and an untrained reader."""
    public = world.rows["public"]
    settings = {"all elements": (ALL, None)}
    settings |= {f"without {e}": ([x for x in ALL if x != e], None) for e in ALL}
    settings |= {f"only {e}": ([e], None) for e in ALL if e != "localisation"}
    settings |= {"rounded to 3 steps": (ALL, coarser(3)), "rounded to 7 steps": (ALL, coarser(7))}
    out = {}
    for name, (use, change) in settings.items():
        reader = fit_reader(practice_tasks(world.table, public, world.ridge, use, change))
        out[name] = {f"{s}>{r}": test_auc(world, r, change(hints[s]) if change else hints[s], f, reader, use)
                     for s, r, f in transfers()}
        print("elements", name, round(float(np.mean(list(out[name].values()))), 4), flush=True)
    for name in ("untrained reader (plain average)",):
        res = {}
        for s, r, f in transfers():
            n = len(world.rows[r])
            m = {k: v[n:].cpu().numpy() for k, v in match(world.view(r), hints[s]).items()}
            z = sum((m[k] - m[k].mean()) / (m[k].std() + 1e-9) for k in SCORES if k != "all")
            res[f"{s}>{r}"] = auroc(world.labels(f, world.rows["test"]), z)
        out[name] = res
        print("elements", name, round(float(np.mean(list(res.values()))), 4), flush=True)
    return out


def guidance(world, hints):
    """Does the hint point where radiologists drew their boxes? 0.5 is chance."""
    boxes = pd.read_csv(cfg.RAW / "BBox_List_2017_Official_NIH.csv").iloc[:, :6]
    boxes.columns = ["image", "finding", "x", "y", "w", "h"]
    row_of = {n: k for k, n in enumerate(world.table["image"])}
    packed = np.load(cfg.CACHE / "anatomy.npy", mmap_mode="r")
    out = {}
    for s in cfg.NODES:
        finding = cfg.NODE_FINDING[s]
        part = boxes[boxes["finding"] == finding]
        rows = np.array([row_of[i] for i in part["image"]])
        theta = lung_frame(torch.from_numpy(unpack(packed[rows])))
        flat = torch.zeros(len(part), 1, MASK_SIZE, MASK_SIZE)
        for k, (x, y, w, h) in enumerate(part[["x", "y", "w", "h"]].to_numpy() / 1024 * MASK_SIZE):
            flat[k, 0, int(y):int(np.ceil(y + h)), int(x):int(np.ceil(x + w))] = 1
        grid = torch.nn.functional.affine_grid(theta, (len(part), 1, 96, 96), align_corners=False)
        inside = torch.nn.functional.adaptive_avg_pool2d(
            torch.nn.functional.grid_sample(flat, grid, align_corners=False), GRID)[:, 0].numpy() > 0.5
        for name, hint in (("real", hints[s]), ("scrambled", scrambled(hints[s], world.seed))):
            region = np.array(hint["localisation"], float)
            hits = [auroc(b.ravel().astype(float), region) for b in inside if 0 < b.sum() < b.size]
            out[f"{finding} {name}"] = {"mean": float(np.mean(hits)), "boxes": len(hits)}
    print("guidance", out, flush=True)
    return out


def damaged_labels(y, keep, noise, rng):
    """A weaker sender: fewer positive records, and a share of its positives that are wrong."""
    out = np.zeros_like(y)
    pos, neg = np.flatnonzero(y > 0.5), np.flatnonzero(y < 0.5)
    n = min(len(pos), keep) if keep else len(pos)
    wrong = int(round(noise * n))
    out[rng.permutation(pos)[:n - wrong]] = 1
    out[rng.permutation(neg)[:wrong]] = 1
    return out


def confidence(world):
    """Across good and bad senders, does confidence (and reported fit) track real quality?"""
    rng = np.random.default_rng(world.seed)
    rows = []
    for s in cfg.NODES:
        y = world.labels(cfg.NODE_FINDING[s], world.rows[s])
        for keep in (30, 100, 300, None):
            for noise in (0.0, 0.3, 0.6, 0.9, 1.0):
                hint, _ = world.make_hint(s, labels=damaged_labels(y, keep, noise, rng))
                for r in cfg.NODES:
                    if r != s:
                        n = len(world.rows[r])
                        m = match(world.view(r), hint)
                        fit = spearmanr(m["expected_effect"][:n].cpu(), m["evidence"][:n].cpu())[0]
                        rows.append({"sender": s, "receiver": r, "keep": keep or 0, "noise": noise,
                                     "confidence": hint["confidence"], "fit": float(fit),
                                     "auroc": test_auc(world, r, hint, cfg.NODE_FINDING[s])})
    d = pd.DataFrame(rows)
    out = {"rank correlation, confidence and real AUROC": float(spearmanr(d["confidence"], d["auroc"])[0]),
           "rank correlation, reported fit and real AUROC": float(spearmanr(d["fit"], d["auroc"], nan_policy="omit")[0]), "rows": rows}
    print("confidence", {k: v for k, v in out.items() if k != "rows"}, flush=True)
    print(d.groupby(["keep", "noise"])[["confidence", "fit", "auroc"]].mean().round(3).to_string(), flush=True)
    return out


def several_senders(world):
    """Three small honest senders against one mistaken sender, with and without repeats."""
    rng = np.random.default_rng(world.seed)
    out = {}
    for s, r, finding in transfers():
        rows, view = world.rows[s], world.view(s)
        y = world.labels(finding, rows)
        parts = np.array_split(rng.permutation(len(rows)), 4)
        hints = []
        for k, part in enumerate(parts):
            sub = View(view.scalar_names, view.channel_names, view.scalars[part], view.cells[part], world.ridge)
            mistaken = k == 3
            c, _ = measure_confidence(sub, y[part], "g", f"{s}{k}", seed=world.seed)
            hints.append(build(sub, y[part], "g", f"{s}{k}", label="Other" if mistaken else finding, confidence=c))
        honest, wrong = hints[:3], hints[3]
        wrong["confidence"] = wrong["class"]["confidence"] = min(0.95, max(h["confidence"] for h in honest) + 0.1)
        label, _, _, scored = winning_cluster(hints)
        single = max(hints, key=lambda h: h["confidence"])["class"]["label"]
        weak = {**honest[0], "confidence": 0.4}
        n = len(world.rows[r])
        each = [world.reader({k: v[n:] for k, v in match(world.view(r), h).items()}, h) for h in honest]
        truth = world.labels(finding, world.rows["test"])
        out[f"{s}>{r}"] = {
            "winner is right": label == finding, "most confident single sender is right": single == finding,
            "cluster confidences": scored, "one weak sender": weak["confidence"],
            "repeated 5 times, history used": combine_confidence([weak] * 5)[0],
            "repeated 5 times, history ignored": 1 - (1 - weak["confidence"]) ** 5,
            "auroc one honest hint": float(np.mean([auroc(truth, e) for e in each])),
            "auroc three honest hints": auroc(truth, np.mean(each, 0))}
        print("several senders", f"{s}>{r}", out[f"{s}>{r}"], flush=True)
    return out


def null_fields(world, hints):
    """Some measurements are missing at the receiver. Null as unknown, against null as absent (zero)."""
    out = {}
    for share in (0.0, 0.2, 0.4, 0.6):
        for style in ("unknown", "absent"):
            aucs = []
            for s, r, finding in transfers():
                view = world.view(r)
                rng = torch.Generator("cuda").manual_seed(world.seed)
                gone = torch.rand(view.scalars.shape, generator=rng, device="cuda") < share
                lowest = view.scalars.amin(0, keepdim=True).expand_as(view.scalars)
                scalars = torch.where(gone, torch.zeros_like(lowest) if style == "unknown" else lowest, view.scalars)
                changed = View(view.scalar_names, view.channel_names, scalars, view.cells, view.ridge, view.reference)
                n = len(world.rows[r])
                m = {k: v[n:] for k, v in match(changed, hints[s], ["manifests", "expected_effect"]).items()}
                aucs.append(auroc(world.labels(finding, world.rows["test"]), m["expected_effect"].cpu().numpy()))
            out[f"{share:.0%} missing, null means {style}"] = float(np.mean(aucs))
    print("null fields", out, flush=True)
    return out


def new_group(world, hints):
    """The receiver fills an announced group. Share of true cases inside it, against the base rate."""
    out = {}
    for s, r, finding in transfers():
        own, _ = world.read(r, hints[s])
        n = len(world.rows[r])
        fit = match(world.view(r), hints[s])["manifests"][:n].cpu().numpy()
        weight = fill_group(fit, own)
        y = world.labels(finding, world.rows[r])
        member = weight > np.quantile(weight, 0.95)
        out[f"{s}>{r}"] = {"base rate": float(y.mean()), "share in best-fitting 5%": float(y[member].mean()),
                           "enrichment": float(y[member].mean() / y.mean())}
    print("new group", out, flush=True)
    return {"transfers": out, "purity bands": PURITY_BANDS}


def main(seed):
    world = World(seed)
    hints = {n: world.make_hint(n)[0] for n in cfg.NODES}
    out = {"guidance": guidance(world, hints), "confidence": confidence(world),
           "several_senders": several_senders(world), "null_fields": null_fields(world, hints),
           "new_group": new_group(world, hints), "elements": elements(world, hints)}
    out["bytes"] = {n: len(json.dumps(h)) for n, h in hints.items()}
    out["step"] = STEP
    (cfg.RUNS / f"mechanism_hint_seed{seed}.json").write_text(json.dumps(out, default=float))
    print(f"MECHANISM_HINT_DONE_{seed}", flush=True)


if __name__ == "__main__":
    for s in [int(a) for a in sys.argv[1:]] or cfg.SEEDS:
        main(s)
