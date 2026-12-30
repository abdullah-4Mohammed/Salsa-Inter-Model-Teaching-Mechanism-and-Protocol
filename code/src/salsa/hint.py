# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Hint module, sender side: turns a node's knowledge of one pattern group into a small readable hint.

A hint holds rounded summary differences between the sender's positive and other images. It never holds
an image, a record, a model weight, a gradient or a prediction.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import torch

STEP = 0.15      # one rounding step, in population standard deviations
LEVELS = 7       # values run from -7 to +7
SCALAR_RIDGE = 0.3  # smoothing for the few single measurements; located fields need more, see Phase 0
LOOK_RIDGE = 10.0   # smoothing for the appearance fields
MIN_GROUP = 20   # no hint is built from fewer positive records
SIZE_BANDS = [0.0, 0.01, 0.03, 0.06, 0.12, 0.25, 0.5, 1.0]
ELEMENTS = ["manifests", "localisation", "evidence", "expected_effect", "class", "distinguishing",
            "confidence", "confidence_history"]
ADDED = ["looks", "opinion"]     # sent only when the manifests hold appearance fields


@dataclass
class View:
    """A node's own manifests, scaled by its own averages. Null fields count as 'no information'."""
    scalar_names: list
    channel_names: list
    scalars: torch.Tensor            # (n, S)
    cells: torch.Tensor              # (n, C * G * G)
    ridge: float = 1.0
    reference: object = None         # rows the averages and the covariance come from; None means all
    cache: dict = field(default_factory=dict)
    looks: torch.Tensor = None       # (n, L * places), appearance fields
    look_names: list = field(default_factory=list)

    @classmethod
    def of(cls, scalars, cells, scalar_names, channel_names, reference=None, ridge=1.0, device="cuda",
           looks=None, look_names=()):
        def scale(x):
            x = torch.as_tensor(np.asarray(x, np.float32)).to(device).flatten(1)
            ref = x if reference is None else x[torch.as_tensor(reference).to(device)]
            known = torch.isfinite(ref)
            count = known.sum(0).clamp(min=1)
            filled = torch.where(known, ref, torch.zeros_like(ref))
            mean = filled.sum(0) / count
            sd = ((torch.where(known, ref - mean, torch.zeros_like(ref)) ** 2).sum(0) / count).sqrt()
            z = (x - mean) / sd.clamp(min=1e-3)
            z[:, sd < 1e-3] = 0
            return torch.nan_to_num(z, nan=0.0).clamp(-5, 5)
        return cls(list(scalar_names), list(channel_names), scale(scalars), scale(cells), ridge, reference,
                   looks=None if looks is None else scale(looks), look_names=list(look_names))

    def part(self, rows):
        """The same manifests for some of the rows only. Scaling is kept."""
        return View(self.scalar_names, self.channel_names, self.scalars[rows], self.cells[rows], self.ridge,
                    looks=None if self.looks is None else self.looks[rows], look_names=self.look_names)

    def solve(self, which, direction):
        """Applies the inverse of the node's own covariance, so overlapping fields are not counted twice."""
        key = which
        if key not in self.cache:
            x = self.block(which)
            x = x if self.reference is None else x[torch.as_tensor(self.reference).to(x.device)]
            cov = x.T @ x / len(x)
            cov.diagonal().add_(self.smoothing(which))
            self.cache[key] = torch.linalg.cholesky(cov)
        return torch.cholesky_solve(direction[:, None], self.cache[key])[:, 0]

    def smoothing(self, which):
        if which != "whole":
            return {"scalars": SCALAR_RIDGE, "looks": LOOK_RIDGE}.get(which, self.ridge)
        parts = [(self.scalars, SCALAR_RIDGE), (self.cells, self.ridge), (self.looks, LOOK_RIDGE)]
        return torch.cat([torch.full((x.shape[1],), r, device=x.device) for x, r in parts])

    def block(self, which):
        if which in ("scalars", "cells", "looks"):
            return getattr(self, which)
        if which == "whole":
            return torch.cat([self.scalars, self.cells, self.looks], 1)
        return torch.cat([self.scalars, self.cells], 1)


def quantise(x):
    return (x / STEP).round().clamp(-LEVELS, LEVELS).to(torch.int8)


def _contrast(x, pos, neg):
    """Difference of averages between two sets of records, in standard deviations."""
    return x[pos].mean(0) - x[neg].mean(0)


def size_band(share):
    return int(np.clip(np.searchsorted(SIZE_BANDS, share, side="right") - 1, 0, len(SIZE_BANDS) - 2))


def simple_model(x, target, penalty=0.03):
    """A penalised logistic regression. target may hold values between 0 and 1. Returns weights and offset."""
    w = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros(1, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=60, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        value = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, target) + penalty / 2 * w @ w
        value.backward()
        return value
    opt.step(loss)
    return w.detach(), b.detach()


def own_opinion(view, y, seed=0):
    """How strongly the sender's own simple model believes each of its records shows the pattern.

    The model is trained on one half of the records and judges the other half, and the reverse. It stays with
    the sender. Only averages weighted by this opinion enter a hint, which steadies them when positives are few.
    """
    x = view.block("whole")
    y = torch.as_tensor(y, device=x.device).float()
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed)).to(x.device)
    out = torch.zeros(len(x), device=x.device)
    for learn, judge in ((order[::2], order[1::2]), (order[1::2], order[::2])):
        w, _ = simple_model(x[learn], y[learn])
        score = x[judge] @ w
        rank = (score.argsort().argsort().float() + 0.5) / len(score)
        out[judge] = torch.erfinv(2 * rank - 1) * 2 ** 0.5  # placed on the normal curve by rank
    return out


def _subgroups(x, count, seed=0):
    """Splits the positive records into variants of the pattern (k-means on measurements)."""
    if count == 1:
        return [torch.arange(len(x), device=x.device)]
    gen = torch.Generator(x.device).manual_seed(seed)
    centre = x[torch.randperm(len(x), generator=gen, device=x.device)[:count]]
    for _ in range(25):
        near = torch.cdist(x, centre).argmin(1)
        centre = torch.stack([x[near == k].mean(0) if (near == k).any() else centre[k] for k in range(count)])
    return [torch.nonzero(near == k)[:, 0] for k in range(count) if (near == k).sum() >= MIN_GROUP]


def build(view, labels, tag, sender, label=None, confidence=None, variants=2, rows=None, when=None):
    """Builds the hint for one pattern group from the sender's own manifests and labels.

    rows restricts the records used. confidence is the sender's group confidence, see `group_confidence`.
    """
    y = torch.as_tensor(np.asarray(labels)).to(view.scalars.device) > 0.5
    allowed = torch.zeros_like(y)
    allowed[torch.arange(len(y)) if rows is None else torch.as_tensor(rows)] = True
    pos, neg = torch.nonzero(y & allowed)[:, 0], torch.nonzero(~y & allowed)[:, 0]
    if len(pos) < MIN_GROUP:
        raise ValueError(f"only {len(pos)} positive records, a hint needs {MIN_GROUP}")
    effect = _contrast(view.scalars, pos, neg)
    evidence = _contrast(view.cells, pos, neg)
    channels, grid = len(view.channel_names), int(round((view.cells.shape[1] / len(view.channel_names)) ** 0.5))

    strength = evidence.reshape(channels, grid * grid).abs().mean(0)
    cut = torch.quantile(strength, torch.tensor([0.5, 0.75, 0.9], device=strength.device))
    region = (strength[:, None] > cut).sum(1)

    score = view.block("both") @ view.solve("both", torch.cat([effect, evidence]))
    low, high = torch.quantile(score[pos], torch.tensor([0.25, 0.75], device=score.device))
    alike = neg[(score[neg] >= low) & (score[neg] <= high)]  # other images that fit the pattern equally well
    alike = alike if len(alike) >= MIN_GROUP else neg[score[neg].argsort(descending=True)[:MIN_GROUP]]
    differs = quantise(_contrast(view.scalars, pos, alike))

    def named(values):
        return {n: int(v) for n, v in zip(view.scalar_names, values.tolist()) if v}

    variants_found = _subgroups(view.scalars[pos], variants) or [torch.arange(len(pos), device=pos.device)]
    q_evidence = quantise(evidence).reshape(channels, -1).tolist()
    now = when or datetime.now(timezone.utc).isoformat(timespec="seconds")
    c = 0.5 if confidence is None else round(float(confidence), 2)
    top = sorted(named(differs).items(), key=lambda kv: -abs(kv[1]))[:5]
    added = {}
    if view.looks is not None:
        def located(names, values):
            rows = quantise(values).reshape(len(names), -1).tolist()
            return {n: row for n, row in zip(names, rows) if any(row)}
        used = torch.cat([pos, neg]).sort().values
        opinion = own_opinion(view.part(used), y[used])

        def leaning(x):
            return 2 * (x[used] * (opinion - opinion.mean())[:, None]).mean(0)
        added = {"looks": located(view.look_names, _contrast(view.looks, pos, neg)),
                 "opinion": {"expected_effect": named(quantise(leaning(view.scalars))),
                             "evidence": located(view.channel_names, leaning(view.cells)),
                             "looks": located(view.look_names, leaning(view.looks))}}
    return {
        **added,
        "group": tag,
        "manifests": [named(quantise(view.scalars[pos[v]].mean(0))) for v in variants_found],
        "localisation": region.tolist(),
        "evidence": {n: row for n, row in zip(view.channel_names, q_evidence) if any(row)},
        "expected_effect": named(quantise(effect)),
        "class": None if label is None else {"label": label, "confidence": c},
        "distinguishing": {
            "values": named(differs),
            "text": "Unlike look-alikes: " + ", ".join(f"{n} {'higher' if v > 0 else 'lower'}" for n, v in top)},
        "confidence": c,
        "confidence_history": [{"node": sender, "time": now, "evidence": f"{sender}:{tag}"}],
        "size_band": size_band(len(pos) / (len(pos) + len(neg))),
    }


def expected_hits(view, labels, tag, sender, looks=20, parts=4, seed=0):
    """Of the `looks` images that fit the hint best, how many really show the pattern.

    Measured by the sender on records kept out of the hint. A receiver can hold the sender to this number.
    """
    from salsa.reader import best_fits, match, match_whole
    y = np.asarray(labels) > 0.5
    part, hits = np.random.default_rng(seed).permutation(len(y)) % parts, []
    for k in range(parts):
        kept = np.flatnonzero(part == k)
        if y[part != k].sum() < MIN_GROUP:
            return 0
        hint = build(view, y, tag, sender, rows=np.flatnonzero(part != k))
        scores = match(view, hint) if view.looks is None else match_whole(view, hint)
        hits.append(y[kept[best_fits({n: v[kept] for n, v in scores.items()}, looks)]].sum())
    return int(round(float(np.mean(hits))))


def group_confidence(recall, balanced_accuracy, records):
    """One number from recall, accuracy and record count for this group. The three inputs are never sent."""
    skill = max(0.0, 2 * balanced_accuracy - 1)
    return float((recall * skill * records / (records + 100)) ** (1 / 3))


def measure_confidence(view, labels, tag, sender, seed=0, share=0.25):
    """The sender tests its own hint on records it kept aside."""
    from salsa.reader import match, match_whole
    y = np.asarray(labels) > 0.5
    order = np.random.default_rng(seed).permutation(len(y))
    kept, used = order[:int(share * len(y))], order[int(share * len(y)):]
    if y[used].sum() < MIN_GROUP or y[kept].sum() < 5:
        return 0.0, {"recall": 0.0, "balanced_accuracy": 0.5, "records": int(y.sum())}
    hint = build(view, y, tag, sender, rows=used)
    score = match(view, hint)["all"] if view.looks is None else match_whole(view, hint)["whole"]
    score = score.cpu().numpy()
    cuts = np.quantile(score[used], np.linspace(0.02, 0.98, 97))
    best = max(cuts, key=lambda t: (score[used][y[used]] > t).mean() - (score[used][~y[used]] > t).mean())
    recall = float((score[kept][y[kept]] > best).mean())
    spec = float((score[kept][~y[kept]] <= best).mean())
    parts = {"recall": recall, "balanced_accuracy": (recall + spec) / 2, "records": int(y.sum())}
    return group_confidence(**parts), parts
