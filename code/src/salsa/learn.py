# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Receiver side learning: decide, adapt, check, then keep or undo.

The receiver trains its own model on its own images. The hint only supplies soft targets.
"""
import copy
from dataclasses import dataclass

import numpy as np

from salsa.hint import SIZE_BANDS

ACCEPT, DOWN_WEIGHT, REJECT = "accept", "down-weight", "reject"


@dataclass
class Policy:
    """The receiver's own limits. Set in Phase 0 on public findings."""
    accept_from: float = 0.45
    reject_below: float = 0.25
    reduced: float = 0.4


def decide(confidence, policy, own_confidence=None):
    """Accept, down-weight or reject. With a local label, the two confidences are compared."""
    if own_confidence is not None and confidence <= own_confidence:
        return REJECT
    if confidence < policy.reject_below:
        return REJECT
    return ACCEPT if confidence >= policy.accept_from else DOWN_WEIGHT


def soft_targets(chance, hint, style="chance"):
    """Turns the reader's output into (targets, weights).

    chance: the target is the chance itself.
    ranked: the best-fitting images, as many as the hint's size band suggests, count as likely examples,
            the clearly different ones as likely non-examples, and the uncertain middle counts little.
    """
    n = len(chance)
    if style == "chance":
        return chance, np.ones(n)
    band = hint["size_band"]
    share = (SIZE_BANDS[band] + SIZE_BANDS[band + 1]) / 2
    rank = (np.argsort(np.argsort(-chance)) + 0.5) / n
    target = 1 / (1 + (rank / share) ** 2)
    weight = np.where(rank < share, 1.0, np.where(rank < 4 * share, 0.3, 1.0))
    return target, weight


class Checkpoint:
    """The last safe state: the model and any labels a hint may change. Restored together."""

    def __init__(self, model, labels=None):
        self.model = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.parts = list(model.parts)
        self.labels = copy.deepcopy(labels)

    def restore(self, model):
        for tag in list(model.parts):
            if tag not in self.parts:
                del model.parts[tag]
        model.load_state_dict(self.model)
        return copy.deepcopy(self.labels)
