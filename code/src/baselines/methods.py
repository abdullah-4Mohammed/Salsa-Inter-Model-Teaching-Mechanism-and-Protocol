# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""The existing methods Salsa is compared with. Each starts from the same weights and data as Salsa."""
import numpy as np
import torch
from torch.nn import functional as F

from experiments import settings as cfg
from experiments.dev_learning import load_start
from experiments.nets import fit, predict, size_in_bytes, to_input
from experiments.phase0_eyes import look_fields
from experiments.phase0_reader import fields
from salsa.hint import View, simple_model


def federated_averaging(world, rounds=15, lr=3e-4):
    """FedAvg with the loss masked to the labels each node holds. All nodes must use the same network.

    Returns test scores per finding for each round, the bytes sent per round, and the final shared model.
    """
    model = load_start("resnet18", len(cfg.PUBLIC_FINDINGS))
    model.new_head("own", len(cfg.TARGETS))
    shared = {k: v.clone() for k, v in model.state_dict().items()}
    size = np.array([len(world.rows[n]) for n in cfg.NODES], float)
    history = []
    for r in range(rounds):
        states = []
        for k, node in enumerate(cfg.NODES):
            model.load_state_dict(shared)
            y = world.table[cfg.TARGETS].to_numpy()[world.rows[node]]
            known = np.zeros_like(y)
            known[:, k] = 1
            step = lr * 0.5 * (1 + np.cos(np.pi * r / rounds))
            fit(model, world.images, world.rows[node], y * known, known, epochs=1, lr=step, seed=world.seed * 100 + r)
            states.append({n: v.clone() for n, v in model.state_dict().items()})
        shared = {n: (sum(w * s[n].float() for w, s in zip(size / size.sum(), states))).to(v.dtype)
                  for n, v in shared.items()}
        model.load_state_dict(shared)
        history.append(predict(model, world.images, world.rows["test"]))
    return history, size_in_bytes(shared) * 2 * len(cfg.NODES), shared


def distil(world, sender_model, receiver_model, tag, public):
    """The sender labels shared public images with its predictions; the receiver learns from those."""
    p = 1 / (1 + np.exp(-predict(sender_model, world.images, public)[:, 0]))
    receiver_model.add_part(tag)
    fit(receiver_model, world.images, public, p, tag=tag, epochs=5, train_trunk=False, seed=world.seed)
    return p.astype(np.float32).nbytes


@torch.inference_mode()
def _embed(world, rows):
    net = load_start("resnet18", len(cfg.PUBLIC_FINDINGS))
    out = [F.adaptive_avg_pool2d(net.parts["own"].tail(net.trunk(to_input(
        world.images[torch.as_tensor(rows[k:k + 512]).to(world.images.device)]))), 1).flatten(1)
        for k in range(0, len(rows), 512)]
    return torch.cat(out).float()


def prototype(world, sender, receiver, finding, ridge=1.0):
    """The sender shares the average feature vector of its positive and other images.

    The receiver uses its own covariance, as Salsa does. Returns scores for own and test rows, and bytes.
    """
    own, mine, test = world.rows[sender], world.rows[receiver], world.rows["test"]
    x = _embed(world, own)
    y = torch.as_tensor(world.labels(finding, own)).to(x.device) > 0.5
    pos, neg = x[y].mean(0), x[~y].mean(0)
    z = _embed(world, np.concatenate([mine, test]))
    mean, sd = z[:len(mine)].mean(0), z[:len(mine)].std(0).clamp(min=1e-4)
    z, d = (z - mean) / sd, (pos - neg) / sd
    cov = z[:len(mine)].T @ z[:len(mine)] / len(mine)
    score = (z @ torch.linalg.solve(cov + ridge * torch.eye(len(cov), device=cov.device), d)).cpu().numpy()
    return score[:len(mine)], score[len(mine):], pos.numel() * 4 * 2


def same_fields(world, sender, receiver, finding):
    """Two existing methods that are given the same fields as Salsa, so that only the message differs.

    classifier: the sender trains a linear model on its fields and sends its weights.
    distil: the sender's linear model labels the public images, and the receiver trains its own on those.
    Returns the test scores and bytes of both.
    """
    n, m = len(world.rows[sender]), len(world.rows[receiver])
    y = torch.as_tensor(world.labels(finding, world.rows[sender])).cuda().float()
    w, b = simple_model(world.view(sender).block("whole")[:n], y)
    test = world.view(receiver).block("whole")[m:]
    rows = world.rows["public"]
    public = View.of(*fields(rows, np.asarray(world.evidence[rows]), cfg.PUBLIC_FINDINGS), ridge=world.ridge, **look_fields(rows))
    given = torch.sigmoid(public.block("whole") @ w + b)
    pupil, _ = simple_model(public.block("whole"), given)
    return {"classifier": (test @ w).cpu().numpy(), "distil_fields": (test @ pupil).cpu().numpy()}, \
        {"classifier": 4 * (len(w) + 1), "distil_fields": 4 * len(rows)}
