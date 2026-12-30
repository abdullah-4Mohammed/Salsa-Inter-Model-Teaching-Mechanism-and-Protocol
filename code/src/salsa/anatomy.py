# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Anatomy part of the feature module: finds the lungs, heart and other structures in every image.

The network is a published anatomy segmentation model. It knows structures, not diseases.
"""
import numpy as np
import torch
import torchxrayvision as xrv

STRUCTURES = [
    "left_clavicle", "right_clavicle", "left_scapula", "right_scapula", "left_lung", "right_lung",
    "left_hilum", "right_hilum", "heart", "aorta", "diaphragm", "mediastinum", "oesophagus", "spine",
]
MASK_SIZE = 112


@torch.inference_mode()
def segment(images, batch=48, device="cuda"):
    """Boolean masks (n, 14, 112, 112), bit-packed on the last axis to save memory."""
    net = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
    packed = np.zeros((len(images), len(STRUCTURES), MASK_SIZE, MASK_SIZE // 8), np.uint8)
    for start in range(0, len(images), batch):
        x = torch.from_numpy(np.asarray(images[start:start + batch])).to(device).float()
        x = (x / 255 * 2048 - 1024)[:, None]
        x = torch.nn.functional.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False)
        with torch.autocast(device, dtype=torch.float16):
            out = net(x)
        out = torch.nn.functional.interpolate(out.float(), size=(MASK_SIZE, MASK_SIZE), mode="area")
        packed[start:start + batch] = np.packbits((out > 0).cpu().numpy(), axis=-1)
    return packed


def unpack(packed):
    """Back to boolean masks."""
    return np.unpackbits(packed, axis=-1).astype(bool)
