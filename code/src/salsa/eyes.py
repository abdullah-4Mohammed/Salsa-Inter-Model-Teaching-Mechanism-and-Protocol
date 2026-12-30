# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Appearance part of the feature module.

A public, general image network (DINOv2, trained by others on general images and used as it is) looks at the large
image. Its patch output is averaged over eight places of the lung frame and reduced to 384 shared numbers per
place. The reduction is learned once on public images and shared by all nodes with the other modules.

These numbers have no name of their own. Each gets a written description, made on public images: which named
measurements rise and fall with it. The description explains part of a number, never all of it.
"""
import numpy as np
import torch
from torch.nn import functional as F

from salsa.anatomy import unpack
from salsa.manifest import _warp, lung_frame

NETWORK = "dinov2_vitl14_reg"  # the larger of two sizes, chosen on public findings
WIDTH, INPUT, SIDE, COMPONENTS = 1024, 518, 37, 384
PLACES = [f"{part}_{level}" for level in ("top", "upper", "lower", "bottom") for part in ("outer", "inner")]
LOOKS = [f"look_{k:03d}" for k in range(COMPONENTS)]


def load_network(folder=None, device="cuda"):
    if folder is not None:
        torch.hub.set_dir(str(folder))
    return torch.hub.load("facebookresearch/dinov2", NETWORK, trust_repo=True).to(device).eval().half()


@torch.inference_mode()
def appearance(net, images, packed, batch=24, device="cuda", out=None):
    """Average patch output over a 4 x 4 split of the lung frame: (n, 16, WIDTH). images: uint8, 512 x 512."""
    out = np.zeros((len(images), 16, WIDTH), np.float16) if out is None else out
    mean = torch.tensor([.485, .456, .406], device=device)[:, None, None]
    sd = torch.tensor([.229, .224, .225], device=device)[:, None, None]
    for start in range(0, len(images), batch):
        x = torch.from_numpy(np.array(images[start:start + batch])).to(device).float()[:, None] / 255
        x = F.interpolate(x, size=(INPUT, INPUT), mode="bicubic", align_corners=False).expand(-1, 3, -1, -1)
        h = net.forward_features(((x - mean) / sd).half())["x_norm_patchtokens"].float()
        h = h.transpose(1, 2).reshape(len(x), WIDTH, SIDE, SIDE)
        masks = torch.from_numpy(unpack(packed[start:start + batch])).to(device)
        cells = F.adaptive_avg_pool2d(_warp(h, lung_frame(masks), 16), 4)
        out[start:start + len(x)] = cells.flatten(2).transpose(1, 2).cpu().numpy()
    return out


def fold(cells):
    """Joins the two sides of the chest: (n, 16, W) becomes (n, 8, W), in the order of PLACES."""
    p = np.asarray(cells, np.float32).reshape(len(cells), 4, 4, -1)
    return np.stack([(p[:, :, 0] + p[:, :, 3]) / 2, (p[:, :, 1] + p[:, :, 2]) / 2], 2).reshape(len(cells), 8, -1)


class Basis:
    """The shared reduction from WIDTH to COMPONENTS numbers."""

    def __init__(self, mean, axes):
        self.mean, self.axes = mean, axes

    @classmethod
    def fit(cls, cells, seed=0, most=60000, device="cuda"):
        x = torch.from_numpy(fold(cells)).to(device).flatten(0, 1)
        mean = x.mean(0)
        pick = torch.randperm(len(x), device=device, generator=torch.Generator(device).manual_seed(seed))[:most]
        return cls(mean, torch.linalg.svd(x[pick] - mean, full_matrices=False)[2][:COMPONENTS])

    def __call__(self, cells, batch=4000):
        """(n, 16, WIDTH) to (n, COMPONENTS, 8), the same layout as other located fields."""
        out = [((torch.from_numpy(fold(cells[k:k + batch])).to(self.mean.device) - self.mean) @ self.axes.T)
               .transpose(1, 2).half().cpu().numpy() for k in range(0, len(cells), batch)]
        return np.concatenate(out)

    def save(self, path):
        torch.save({"mean": self.mean.cpu(), "axes": self.axes.cpu()}, path)

    @classmethod
    def load(cls, path, device="cuda"):
        saved = torch.load(path)
        return cls(saved["mean"].to(device), saved["axes"].to(device))


def describe(looks, named, names, top=3, ridge=0.01):
    """Written descriptions of the look fields, from public images.

    looks: (n, COMPONENTS, 8). named: (n, S) scaled named measurements. Returns for each field the text and the
    share of its variation that the named measurements explain (on images not used for the fit).
    """
    x = named - named.mean(0)
    y = looks.flatten(1)
    y = (y - y.mean(0)) / y.std(0).clamp(min=1e-6)
    half = len(x) // 2
    a, b = slice(0, half), slice(half, None)
    w = torch.linalg.solve(x[a].T @ x[a] / half + ridge * torch.eye(x.shape[1], device=x.device), x[a].T @ y[a] / half)
    left = ((y[b] - x[b] @ w) ** 2).mean(0) / y[b].var(0)
    known = (1 - left).clamp(min=0).reshape(looks.shape[1], -1)
    r = (x.T @ y / len(x) / x.std(0).clamp(min=1e-6)[:, None]).reshape(x.shape[1], looks.shape[1], -1).mean(2)
    texts = []
    for k in range(looks.shape[1]):
        order = r[:, k].abs().argsort(descending=True)[:top].tolist()
        texts.append("goes with " + ", ".join(f"{names[i]} {'higher' if r[i, k] > 0 else 'lower'}" for i in order))
    return texts, known.mean(1).cpu().numpy()
