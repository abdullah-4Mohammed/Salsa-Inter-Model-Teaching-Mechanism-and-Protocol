# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Visual words: a larger shared vocabulary, learned from public images without any labels.

The feature module's network describes each place in an image. Places that look alike are gathered into a fixed
number of words. Each word then gets a written definition from the named fields measured at the same places,
for example "bright, smooth, lower outer, close to dense_opacity", so a person can read what it stands for.
"""
import numpy as np
import torch
from torch.nn import functional as F

from salsa.anatomy import unpack
from salsa.manifest import GRID, _warp, lung_frame


@torch.inference_mode()
def _maps(net, images, pick, to_input, device="cuda"):
    with torch.autocast(device, dtype=torch.bfloat16):
        h = net.tail(net.trunk(to_input(images[torch.as_tensor(pick).to(images.device)])))
    return F.normalize(h.float(), dim=1)


@torch.inference_mode()
def learn_words(net, images, packed, rows, to_input, count=48, per_image=12, batch=256, seed=0, device="cuda"):
    """Groups places inside the lung frame of public images (k-means on direction)."""
    gen = torch.Generator(device).manual_seed(seed)
    places = []
    for start in range(0, len(rows), batch):
        pick = rows[start:start + batch]
        theta = lung_frame(torch.from_numpy(unpack(packed[pick])).to(device))
        h = _warp(_maps(net, images, pick, to_input), theta, GRID).flatten(2).transpose(1, 2)
        k = torch.randint(GRID * GRID, (len(pick), per_image), generator=gen, device=device)
        places.append(torch.gather(h, 1, k[..., None].expand(-1, -1, h.shape[-1])).flatten(0, 1).half())
    x = F.normalize(torch.cat(places).float(), dim=1)
    centre = x[torch.randperm(len(x), generator=gen, device=device)[:count]]
    for _ in range(30):
        near = (x @ centre.T).argmax(1)
        total = torch.zeros_like(centre).index_add_(0, near, x)
        empty = torch.bincount(near, minlength=count) == 0
        total[empty] = x[torch.randint(len(x), (int(empty.sum()),), generator=gen, device=device)]
        centre = F.normalize(total, dim=1)
    return centre


@torch.inference_mode()
def word_fields(net, words, images, packed, rows, to_input, batch=256, sharp=20.0, device="cuda"):
    """How much each place looks like each word: (n, words, GRID, GRID), between 0 and 1 over the words."""
    out = np.zeros((len(rows), len(words), GRID, GRID), np.float16)
    for start in range(0, len(rows), batch):
        pick = rows[start:start + batch]
        theta = lung_frame(torch.from_numpy(unpack(packed[pick])).to(device))
        share = torch.softmax(torch.einsum("bchw,kc->bkhw", _maps(net, images, pick, to_input), words) * sharp, 1)
        out[start:start + len(pick)] = _warp(share, theta, GRID).cpu().numpy()
    return out
