# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Second set of named measurements: classic signs that a radiologist looks for, one per side.

Every value is measured on the image with the help of the anatomy masks. A value that
cannot be measured is null.
"""
import numpy as np
import torch
from torch.nn import functional as F

from salsa.anatomy import unpack
from salsa.manifest import FRAME, S, _warp, lung_frame

PER_SIDE = ["corner_depth", "corner_brightness", "corner_texture", "diaphragm_sharpness", "heart_border_sharpness",
            "rim_brightness_upper", "rim_texture_upper", "rim_brightness_lower", "white_share_lower", "white_share_upper",
            "dark_share_upper", "dark_share_lower", "lung_reach"]
SIGNS = [f"{n}_{k}" for n in PER_SIDE for k in ("stronger_side", "weaker_side")]


def _mean(value, where, least=12):
    total = where.sum((1, 2))
    out = (value * where).sum((1, 2)) / total.clamp(min=1)
    return torch.where(total < least, torch.full_like(out, float("nan")), out)


def _border(mask, shift):
    """Pixels just inside the mask on the side given by shift = (rows, columns)."""
    moved = torch.roll(mask, shifts=shift, dims=(1, 2))
    return mask & ~moved


def _thick(mask, by=1):
    return F.max_pool2d(mask.float()[:, None], 2 * by + 1, 1, by)[:, 0]


@torch.inference_mode()
def sign_fields(images, packed, batch=512, device="cuda"):
    """Returns (n, len(SIGNS)). Each sign is given for the side where it is higher and the side where it is lower."""
    out = np.full((len(images), len(SIGNS)), np.nan, np.float32)
    row = (torch.arange(FRAME, device=device).float() + 0.5)[None, :, None] / FRAME
    for start in range(0, len(images), batch):
        stop = min(start + batch, len(images))
        img = torch.from_numpy(np.array(images[start:stop])).to(device).float()[:, None] / 255
        m = torch.from_numpy(unpack(packed[start:stop])).to(device)
        theta = lung_frame(m)
        small = F.interpolate(img, size=m.shape[-1], mode="area")
        lungs = (m[:, S["left_lung"]] | m[:, S["right_lung"]])[:, None].float()
        count = lungs.sum((2, 3), keepdim=True).clamp(min=1)
        mean = (small * lungs).sum((2, 3), keepdim=True) / count
        sd = (((small - mean) ** 2 * lungs).sum((2, 3), keepdim=True) / count).sqrt().clamp(min=0.02)
        view = _warp((img - mean) / sd, theta, FRAME).clamp(-6, 6)[:, 0]
        fine = (view - F.avg_pool2d(view[:, None], 5, 1, 2)[:, 0]).abs()
        down = (torch.roll(view, -2, 1) - torch.roll(view, 2, 1)).abs()
        across = (torch.roll(view, -2, 2) - torch.roll(view, 2, 2)).abs()
        sides = []
        for name in ("left_lung", "right_lung"):
            lung = _warp(m[:, S[name]][:, None].float(), theta, FRAME)[:, 0] > 0.5
            has = lung.sum((1, 2)) > 200
            cols = lung.any(1)
            first = cols.float().argmax(1)
            last = FRAME - 1 - cols.flip(1).float().argmax(1)
            left_of_image = ((first + last) / 2 < FRAME / 2)  # which way the outer edge points
            pos = torch.arange(FRAME, device=device)[None]
            share = (pos - first[:, None]) / (last - first).clamp(min=1)[:, None]
            outward = torch.where(left_of_image[:, None], 1 - share, share)  # 1 at the outer edge, 0 at the inner edge
            bottom = torch.where(cols, FRAME - 1 - lung.flip(1).float().argmax(1), torch.zeros_like(pos)).float()
            outer, middle = cols & (outward > 0.7), cols & (outward > 0.3) & (outward <= 0.7)
            reach = torch.where(outer, bottom, torch.zeros_like(bottom)).amax(1)
            dome = (bottom * middle).sum(1) / middle.sum(1).clamp(min=1)
            wide = (outward > 0.6)[:, None, :] & (outward <= 1.05)[:, None, :]
            corner = (wide & (row > 0.72) & (row < 0.95)).float()  # fixed place in the chest, not the lung mask
            edge_down = _thick(_border(lung, (-1, 0)) & (outward > 0.15)[:, None, :])
            inner_shift = torch.roll(lung, 1, 2), torch.roll(lung, -1, 2)
            inner = torch.where(left_of_image[:, None, None], lung & ~inner_shift[1], lung & ~inner_shift[0])
            inner = _thick(inner & (row > 0.45) & (row < 0.85))
            rim = lung & (outward > 0.75)[:, None, :]
            up, low = (row < 0.45), (row >= 0.55)
            white, dark = (view > 1.0).float(), (view < -1.0).float()
            values = torch.stack([
                (reach - dome) / FRAME, _mean(view, corner), _mean(fine, corner), _mean(down, edge_down),
                _mean(across, inner), _mean(view, (rim & up).float()), _mean(fine, (rim & up).float()),
                _mean(view, (rim & low).float()), _mean(white, (lung & low).float()), _mean(white, (lung & up).float()),
                _mean(dark, (lung & up).float()), _mean(dark, (lung & low).float()), reach / FRAME], 1)
            values[~has] = float("nan")
            sides.append(values)
        a, b = sides
        high = torch.fmax(a, b)
        lower = torch.fmin(a, b)
        block = torch.stack([high, lower], 2).flatten(1)
        block[~torch.isfinite(block)] = float("nan")
        out[start:stop] = block.cpu().numpy()
    return out


def by_side(cells, channels, grid=12):
    """Located values as 'stronger side' and 'weaker side' instead of image left and right.

    Many findings sit on one side only, and either side is possible. An average over patients then halves the
    difference on both sides. Folding the two sides together keeps it whole. Same number of values as before.
    """
    x = np.asarray(cells, np.float32).reshape(len(cells), channels, grid, grid)
    mirror = x[..., ::-1]
    half = grid // 2
    return np.concatenate([np.maximum(x, mirror)[..., :half], np.minimum(x, mirror)[..., :half][..., ::-1]], -1)
