# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Manifest module: turns one image into a fixed set of named fields.

Two kinds of field: single measurements (heart-to-chest ratio, zone brightness, ...) and located
descriptors, which hold one value per cell of a 12 x 12 grid laid over the lungs. A field that cannot
be measured is null (NaN). Null means unknown, never absent.
"""
import numpy as np
import torch
from torch.nn import functional as F

from salsa.anatomy import STRUCTURES, unpack
from salsa.describe import DESCRIPTORS

GRID = 12
FRAME = 96
BASE_CHANNELS = ["brightness", "local_contrast", "horizontal_edges", "vertical_edges", "fine_texture",
                 "heart_cover", "lung_cover", "diaphragm_cover", "mediastinum_cover"]
ZONES = [f"{side}_{level}" for side in ("image_left", "image_right") for level in ("upper", "middle", "lower")]
BASE_SCALARS = (
    ["heart_to_chest_ratio", "heart_area_to_lung_area", "heart_height_ratio", "left_lung_area", "right_lung_area",
     "lung_area_balance", "left_lung_height", "right_lung_height", "lung_height_balance", "lungs_aspect",
     "mediastinum_width_ratio", "aorta_area", "diaphragm_area", "diaphragm_level", "clavicle_balance",
     "exposure_mean", "exposure_spread"]
    + [f"zone_brightness_{z}" for z in ZONES] + [f"zone_texture_{z}" for z in ZONES]
    + ["zone_brightness_gap_upper", "zone_brightness_gap_middle", "zone_brightness_gap_lower"]
    + ["age", "male", "ap_view"])
CHANNELS = BASE_CHANNELS + list(DESCRIPTORS.values())
S = {name: k for k, name in enumerate(STRUCTURES)}


def _extent(mask, axis):
    """First and last occupied position along an axis, as a share of the frame."""
    line = mask.any(axis).float()
    size = line.shape[-1]
    first = line.argmax(-1).float()
    last = size - 1 - line.flip(-1).argmax(-1).float()
    empty = line.sum(-1) == 0
    first[empty], last[empty] = float("nan"), float("nan")
    return first / size, (last + 1) / size


def lung_frame(masks):
    """The box around both lungs, with a margin, as an affine transform. Whole image if lungs are not found."""
    lungs = masks[:, S["left_lung"]] | masks[:, S["right_lung"]]
    x0, x1 = _extent(lungs, 1)
    y0, y1 = _extent(lungs, 2)
    bad = ~((x1 - x0 > 0.25) & (y1 - y0 > 0.25))
    x0, x1, y0, y1 = [torch.where(bad, torch.full_like(v, d), v) for v, d in ((x0, 0.), (x1, 1.), (y0, 0.), (y1, 1.))]
    mx, my = 0.06 * (x1 - x0), 0.08 * (y1 - y0)
    x0, x1, y0, y1 = x0 - mx, x1 + mx, y0 - my, y1 + my * 2
    theta = torch.zeros(len(masks), 2, 3, device=masks.device)
    theta[:, 0, 0], theta[:, 0, 2] = x1 - x0, x0 + x1 - 1
    theta[:, 1, 1], theta[:, 1, 2] = y1 - y0, y0 + y1 - 1
    return theta


def _warp(x, theta, size):
    return F.grid_sample(x, F.affine_grid(theta, (len(x), x.shape[1], size, size), align_corners=False),
                         align_corners=False, padding_mode="zeros")


def _cells(x):
    return F.adaptive_avg_pool2d(x, GRID)


@torch.inference_mode()
def base_fields(images, packed, age, male, ap_view, batch=512, device="cuda"):
    """Measurements and located descriptors that need no training. Returns (scalars, cells)."""
    scalars = np.full((len(images), len(BASE_SCALARS)), np.nan, np.float32)
    cells = np.zeros((len(images), len(BASE_CHANNELS), GRID, GRID), np.float16)
    for start in range(0, len(images), batch):
        stop = min(start + batch, len(images))
        img = torch.from_numpy(np.array(images[start:stop])).to(device).float()[:, None] / 255
        m = torch.from_numpy(unpack(packed[start:stop])).to(device)
        theta = lung_frame(m)
        lungs = (m[:, S["left_lung"]] | m[:, S["right_lung"]])[:, None].float()
        small = F.interpolate(img, size=m.shape[-1], mode="area")
        count = lungs.sum((2, 3), keepdim=True).clamp(min=1)
        mean = (small * lungs).sum((2, 3), keepdim=True) / count
        sd = (((small - mean) ** 2 * lungs).sum((2, 3), keepdim=True) / count).sqrt().clamp(min=0.02)

        view = _warp((img - mean) / sd, theta, FRAME).clamp(-6, 6)
        cover = _warp(torch.stack([m[:, S["heart"]], m[:, S["left_lung"]] | m[:, S["right_lung"]],
                                   m[:, S["diaphragm"]], m[:, S["mediastinum"]]], 1).float(), theta, FRAME)
        smooth = F.avg_pool2d(view, 5, 1, 2)
        dx = F.pad((view[..., 1:] - view[..., :-1]).abs(), (0, 1))
        dy = F.pad((view[..., 1:, :] - view[..., :-1, :]).abs(), (0, 0, 0, 1))
        cell_mean = _cells(view)
        spread = (_cells(view ** 2) - cell_mean ** 2).clamp(min=0).sqrt()
        cells[start:stop] = torch.cat([cell_mean, spread, _cells(dy), _cells(dx), _cells((view - smooth).abs()),
                                       _cells(cover)], 1).cpu().numpy()

        area = m.float().mean((2, 3))
        ext_x = {k: _extent(m[:, S[k]], 1) for k in ("left_lung", "right_lung", "heart", "mediastinum")}
        ext_y = {k: _extent(m[:, S[k]], 2) for k in ("left_lung", "right_lung", "heart", "diaphragm")}
        both_x = _extent(lungs[:, 0].bool(), 1)
        both_y = _extent(lungs[:, 0].bool(), 2)
        chest = both_x[1] - both_x[0]
        left, right = area[:, S["left_lung"]], area[:, S["right_lung"]]
        hl, hr = [ext_y[k][1] - ext_y[k][0] for k in ("left_lung", "right_lung")]
        cl, cr = area[:, S["left_clavicle"]], area[:, S["right_clavicle"]]
        values = [
            (ext_x["heart"][1] - ext_x["heart"][0]) / chest, area[:, S["heart"]] / (left + right),
            (ext_y["heart"][1] - ext_y["heart"][0]) / (both_y[1] - both_y[0]), left, right,
            (left - right) / (left + right), hl, hr, hl - hr, (both_y[1] - both_y[0]) / chest,
            (ext_x["mediastinum"][1] - ext_x["mediastinum"][0]) / chest, area[:, S["aorta"]], area[:, S["diaphragm"]],
            ext_y["diaphragm"][0], (cl - cr) / (cl + cr), img.mean((1, 2, 3)), img.std((1, 2, 3))]
        zone_lung = _warp(lungs, theta, FRAME)
        fine = (view - smooth).abs()
        halves = [slice(0, FRAME // 2), slice(FRAME // 2, FRAME)]
        thirds = [slice(k * FRAME // 3, (k + 1) * FRAME // 3) for k in range(3)]
        bright, texture = [], []
        for h in halves:
            for t in thirds:
                w = zone_lung[:, 0, t, h]
                total = w.sum((1, 2))
                total = torch.where(total < 20, torch.full_like(total, float("nan")), total)
                bright.append((view[:, 0, t, h] * w).sum((1, 2)) / total)
                texture.append((fine[:, 0, t, h] * w).sum((1, 2)) / total)
        gaps = [(bright[k] - bright[k + 3]).abs() for k in range(3)]
        block = torch.stack(values + bright + texture + gaps, 1)
        block[~torch.isfinite(block)] = float("nan")
        scalars[start:stop, :block.shape[1]] = block.cpu().numpy()
    scalars[:, -3], scalars[:, -2], scalars[:, -1] = age, male, ap_view
    return scalars, cells


@torch.inference_mode()
def evidence_fields(net, images, packed, rows, to_input, batch=256, device="cuda"):
    """Located values of the learned descriptors, laid on the same lung grid."""
    out = np.zeros((len(rows), net.maps.out_channels, GRID, GRID), np.float16)
    for start in range(0, len(rows), batch):
        pick = rows[start:start + batch]
        m = torch.from_numpy(unpack(packed[pick])).to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            maps = net.evidence(to_input(images[torch.as_tensor(pick).to(images.device)]))
        out[start:start + len(pick)] = _warp(maps.float(), lung_frame(m), GRID).cpu().numpy()
    return out
