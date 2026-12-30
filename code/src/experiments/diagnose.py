# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Where is accuracy lost between the X-ray and the hint?

Every step of the chain is scored on the same images, from the finished hint back to the pixels:
hint as sent, the same hint without rounding, the best linear reading of the manifests, the best
non-linear reading, and a network trained on the pixels. The largest drop shows where accuracy is lost.

Public findings are scored on the other half of the public patients. The three target findings are scored
only on records that the sender itself kept aside, so no hidden label is used.
"""
import json
import pickle

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments import settings as cfg
from experiments.common import World
from experiments.data import holdout, load_images, load_table, split
from experiments.dev_learning import load_start
from experiments.metrics import auroc, full
from experiments.nets import DEVICE, fit, predict
from experiments.phase0_networks import FOLDS
from experiments.phase0_reader import practice_views
from salsa.hint import View, build, measure_confidence
from salsa.reader import Reader, match, reader_inputs


def linear(x, y, strength):
    """Logistic regression on the GPU."""
    w = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(1, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=60, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        value = F.binary_cross_entropy_with_logits(x @ w + b, y) + strength * (w ** 2).sum()
        value.backward()
        return value
    opt.step(loss)
    return lambda z: z @ w.detach()


def layered(x, y, epochs, seed=0):
    """A small network on the manifest fields."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Dropout(0.3), nn.Linear(x.shape[1], 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 1)).to(DEVICE)
    steps = epochs * (len(x) // 256)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps + 1)
    for _ in range(steps):
        pick = torch.randint(len(x), (256,), device=x.device)
        loss = F.binary_cross_entropy_with_logits(net(x[pick])[:, 0], y[pick])
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    net.eval()
    return lambda z: net(z)[:, 0].detach()


def best(options, x, y, z):
    """Picks a setting on a quarter of the training records, then trains on all of them."""
    cut = int(0.75 * len(x))
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(1)).to(x.device)
    a, b = order[:cut], order[cut:]
    pick = max(options, key=lambda o: auroc(y[b].cpu().numpy(), options[o](x[a], y[a])(x[b]).cpu().numpy()))
    return options[pick](x, y)(z), pick


def chain(x, y, z):
    """Scores for the rows z from readings of the manifests that were trained on (x, y)."""
    y = torch.as_tensor(y, dtype=torch.float32, device=DEVICE)
    mean = x[y > 0.5].mean(0) - x[y < 0.5].mean(0)
    cov = x.T @ x / len(x)
    out = {}
    for ridge in (1.0, 3.0, 10.0):
        out[f"unrounded, smoothing {ridge:g}"] = z @ torch.linalg.solve(cov + ridge * torch.eye(len(cov), device=DEVICE), mean)
    out["best linear"], a = best({s: (lambda p, q, s=s: linear(p, q, s)) for s in (1e-4, 1e-3, 1e-2, 1e-1)}, x, y, z)
    out["best non-linear"], b = best({e: (lambda p, q, e=e: layered(p, q, e)) for e in (3, 8, 20)}, x, y, z)
    return {k: v.cpu().numpy() for k, v in out.items()}, (a, b)


def show(name, y, scores, out):
    share = float(np.mean(y))
    row = {k: {m: v for m, v in full(y, s, share).items() if m in ("auroc", "auprc", "recall_at_90_specificity")}
           for k, s in scores.items()}
    print(name, int(np.sum(y)), {k: (round(v["auroc"], 3), round(v["recall_at_90_specificity"], 3)) for k, v in row.items()}, flush=True)
    out[name] = {"positives": int(np.sum(y)), "scores": row}
    (cfg.RUNS / "diagnose.json").write_text(json.dumps(out))


def main():
    table, out = load_table(), {}
    public = split(table, 0)["public"]
    images = torch.from_numpy(np.array(load_images(table)[public])).to(DEVICE)
    place = {r: k for k, r in enumerate(public)}
    with open(cfg.CACHE / "reader.pkl", "rb") as f:
        saved = pickle.load(f)
    tasks = []
    for fold, hidden, sender, receiver, sr, rr in practice_views(table, public, saved["ridge"]):
        x, z = sender.block("both"), receiver.block("both")
        for finding in hidden:
            y = table[finding].to_numpy()
            c, _ = measure_confidence(sender, y[sr], finding, "a")
            hint = build(sender, y[sr], finding, "a", label=finding, confidence=c)
            tasks.append({"fold": fold, "finding": finding, "in": reader_inputs(match(receiver, hint), hint), "y": y[rr],
                          "chain": chain(x, y[sr], z)[0], "sr": sr, "rr": rr, "ys": y[sr]})
    torch.cuda.empty_cache()
    done = set()
    for t in tasks:
        if t["finding"] in done or t["ys"].sum() < 100:
            continue
        done.add(t["finding"])
        rest = [o for o in tasks if o["finding"] != t["finding"]]
        reader = Reader().fit([o["in"] for o in rest], [o["y"] for o in rest])
        scores = {"hint": reader.model.predict_proba(t["in"])[:, 1], **t["chain"]}
        model = load_start("resnet18", len(cfg.PUBLIC_FINDINGS) - len(FOLDS[t["fold"]]), f"fold{t['fold']}")
        model.new_head("own")
        fit(model, images, np.array([place[r] for r in t["sr"]]), t["ys"], epochs=5)
        scores["pixels"] = predict(model, images, np.array([place[r] for r in t["rr"]]))[:, 0]
        show(t["finding"], t["y"], scores, out)
    del images
    torch.cuda.empty_cache()

    world = World(0)
    for node in cfg.NODES:
        finding, rows = cfg.NODE_FINDING[node], world.rows[node]
        used, kept = holdout(table, rows, 0.25, 21)
        where = {r: k for k, r in enumerate(rows)}
        a, b = np.array([where[r] for r in used]), np.array([where[r] for r in kept])
        view, y = world.view(node), world.labels(finding, rows)
        own = View(view.scalar_names, view.channel_names, view.scalars[:len(rows)], view.cells[:len(rows)], world.ridge)
        c, _ = measure_confidence(View(own.scalar_names, own.channel_names, own.scalars[a], own.cells[a], world.ridge), y[a], node, node)
        hint = build(own, y, node, node, label=finding, confidence=c, rows=a)
        x = own.block("both")
        scores = {"hint": world.reader(match(own, hint), hint)[b], **chain(x[a], y[a], x[b])[0]}
        model = load_start("resnet18", len(cfg.PUBLIC_FINDINGS))
        model.new_head("own")
        fit(model, world.images, used, y[a], epochs=5)
        scores["pixels"] = predict(model, world.images, kept)[:, 0]
        show(finding, y[b], scores, out)
    print("DIAGNOSE_DONE", flush=True)


if __name__ == "__main__":
    main()
