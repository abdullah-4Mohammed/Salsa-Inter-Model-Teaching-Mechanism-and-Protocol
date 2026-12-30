# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Pattern grouping module: soft membership, best-fit group, ties, and filling an announced group."""
import numpy as np

PURITY_BANDS = {"low": 0.0, "medium": 0.4, "high": 0.7}


def membership(chances):
    """Soft scores per group, one row per image, each between 0 and 1. An image may belong to several groups."""
    tags = list(chances)
    return tags, np.stack([np.clip(chances[t], 0, 1) for t in tags], 1)


def primary_group(scores, consistency=None, tolerance=1e-9):
    """The best-fit group of each image. A tie goes to the group whose score is steadiest.

    consistency: same shape as scores. How stable each score is when the image is shifted, turned or
    re-exposed in ways that keep the pattern. All memberships are kept, only the primary is chosen here.
    """
    best = scores.max(1, keepdims=True)
    tied = scores >= best - tolerance
    if consistency is None:
        return tied.argmax(1)
    return np.where(tied, consistency, -np.inf).argmax(1)


def fill_group(fit, chance, minimum_fit=0.0, minimum_size=20):
    """Places the images that fit an announced group. Returns weights; empty if the group would be too small."""
    weight = np.where(fit > minimum_fit, chance, 0.0)
    return weight if (weight > 0).sum() >= minimum_size else np.zeros_like(weight)
