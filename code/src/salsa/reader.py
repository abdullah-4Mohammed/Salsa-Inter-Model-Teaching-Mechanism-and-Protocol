# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Hint module, receiver side: finds the described pattern in the receiver's own images.

Matching compares the hint with the receiver's own manifests. The reader then turns match scores into a
soft target between 0 and 1. How to do that is a skill learned in Phase 0 on other, public findings.
"""
import numpy as np
import torch
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression

from salsa.hint import SIZE_BANDS, STEP

SCORES = ["manifests", "expected_effect", "evidence", "located_evidence", "distinguishing", "all"]
WHOLE_SCORES = ["expected_effect", "evidence", "looks", "whole", "opinion"]  # read when a hint has appearance fields


def _vector(named, names, device):
    index = {n: k for k, n in enumerate(names)}
    out = torch.zeros(len(names), device=device)
    for n, v in named.items():
        if n in index:
            out[index[n]] = v * STEP
    return out


def _rows(named, names, places, device):
    out = torch.zeros(len(names), places, device=device)
    index = {n: k for k, n in enumerate(names)}
    for n, row in named.items():
        if n in index:
            out[index[n]] = torch.tensor(row, device=device) * STEP
    return out.flatten()


def match_whole(view, hint, use=("labels", "opinion")):
    """Fits all fields of the manifests together, once with the sender's averages by label and
    once with its averages by opinion."""
    device, places = view.scalars.device, view.looks.shape[1] // len(view.look_names)
    cells = view.cells.shape[1] // len(view.channel_names)

    def direction(part):
        return (_vector(part["expected_effect"], view.scalar_names, device),
                _rows(part["evidence"], view.channel_names, cells, device),
                _rows(part["looks"], view.look_names, places, device))
    effect, evidence, looks = direction(hint)
    zero = torch.zeros(len(view.scalars), device=device)
    out = {name: zero for name in WHOLE_SCORES}
    if "labels" in use:
        out["expected_effect"] = view.scalars @ view.solve("scalars", effect)
        out["evidence"] = view.cells @ view.solve("cells", evidence)
        out["looks"] = view.looks @ view.solve("looks", looks)
        out["whole"] = view.block("whole") @ view.solve("whole", torch.cat([effect, evidence, looks]))
    if "opinion" in use:
        out["opinion"] = view.block("whole") @ view.solve("whole", torch.cat(direction(hint["opinion"])))
    return out


def match(view, hint, use=None):
    """How well each of the receiver's images fits each element of the hint. `use` limits the elements."""
    use = set(use or ["manifests", "localisation", "evidence", "expected_effect", "distinguishing"])
    device, zero = view.scalars.device, torch.zeros(len(view.scalars), device=view.scalars.device)
    out = {name: zero for name in SCORES}
    effect = _vector(hint["expected_effect"], view.scalar_names, device)
    cells = view.cells.shape[1] // len(view.channel_names)
    evidence = torch.zeros(len(view.channel_names), cells, device=device)
    for k, name in enumerate(view.channel_names):
        if name in hint["evidence"]:
            evidence[k] = torch.tensor(hint["evidence"][name], device=device) * STEP
    # guidance raises the weight of the indicated cells and never removes the others
    region = 0.25 + 0.25 * torch.tensor(hint["localisation"], device=device).float()
    located = (evidence * region).flatten()
    evidence = evidence.flatten()

    if "manifests" in use:
        fits = []
        for m in hint["manifests"]:
            d = _vector(m, view.scalar_names, device)
            w = view.solve("scalars", d)
            fits.append(view.scalars @ w - 0.5 * d @ w)
        out["manifests"] = torch.stack(fits).amax(0)
    if "expected_effect" in use:
        out["expected_effect"] = view.scalars @ view.solve("scalars", effect)
    if "evidence" in use:
        out["evidence"] = view.cells @ view.solve("cells", evidence)
        if "localisation" in use:
            out["located_evidence"] = view.cells @ located
    if "distinguishing" in use:
        out["distinguishing"] = view.scalars @ view.solve(
            "scalars", _vector(hint["distinguishing"]["values"], view.scalar_names, device))
    whole = torch.cat([effect * ("expected_effect" in use),
                       (located if "localisation" in use else evidence) * ("evidence" in use)])
    if whole.abs().sum() > 0:
        out["all"] = view.block("both") @ view.solve("both", whole)
    return out


def best_fits(scores, count):
    """The images that fit the hint best, by all of its parts together."""
    a, b = [scores[k] for k in (("whole", "opinion") if "whole" in scores else ("expected_effect", "evidence"))]
    return (a / a.std() + b / b.std()).argsort(descending=True)[:count].cpu().numpy()


def _normal_scores(x):
    """Places each score by its rank among the receiver's own images, so scales agree between nodes."""
    x = x.cpu().numpy() if torch.is_tensor(x) else x
    if np.ptp(x) == 0:
        return np.zeros(len(x))
    return norm.ppf((rankdata(x) - 0.5) / len(x))


def reader_inputs(scores, hint):
    names = WHOLE_SCORES if "opinion" in scores else SCORES
    s = np.stack([_normal_scores(scores[k]) for k in names], 1)
    band = hint["size_band"]
    middle = (SIZE_BANDS[band] + SIZE_BANDS[band + 1]) / 2
    prior = np.full((len(s), 1), np.log(middle / (1 - middle)))
    return np.concatenate([s, s * hint["confidence"], prior], 1)


class Reader:
    """Learned in Phase 0. Maps match scores to the chance that an image shows the pattern."""

    def __init__(self):
        self.model = LogisticRegression(C=0.05, max_iter=2000)

    def fit(self, inputs, labels):
        """inputs, labels: one entry per practice task on a public finding. Each task counts equally."""
        weight = np.concatenate([np.full(len(y), 1 / len(y)) for y in labels])
        self.model.fit(np.concatenate(inputs), np.concatenate(labels), sample_weight=weight * 20000)
        return self

    def __call__(self, scores, hint):
        return self.model.predict_proba(reader_inputs(scores, hint))[:, 1]
