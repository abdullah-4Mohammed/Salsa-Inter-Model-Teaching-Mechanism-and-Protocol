# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Task models and the training loop shared by Salsa and every comparison method."""
import copy
import math

import torch
import torchvision.models as tvm
from torch import nn
from torch.nn import functional as F

DEVICE = "cuda"
MEAN, STD = 0.449, 0.226


def _parts(arch):
    """Splits a standard network into early layers, last stage and output width."""
    if arch == "resnet18":
        net = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)
        trunk = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)
        return trunk, net.layer4, 512
    if arch == "resnet50_fine":  # last stage keeps the finer 14 x 14 map
        net = tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT, replace_stride_with_dilation=[False, False, True])
        trunk = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)
        return trunk, net.layer4, 2048
    if arch == "densenet121":
        blocks = list(tvm.densenet121(weights=tvm.DenseNet121_Weights.DEFAULT).features)
        return nn.Sequential(*blocks[:-2]), nn.Sequential(*blocks[-2:], nn.ReLU()), 1024
    if arch == "efficientnet_b0":
        blocks = list(tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT).features)
        return nn.Sequential(*blocks[:6]), nn.Sequential(*blocks[6:]), 1280
    raise ValueError(arch)


class Part(nn.Module):
    """A last stage with its own output head. One per pattern group when learning is isolated."""

    def __init__(self, tail, width, outputs):
        super().__init__()
        self.tail = tail
        self.head = nn.Linear(width, outputs)

    def forward(self, h):
        h = F.adaptive_avg_pool2d(self.tail(h), 1).flatten(1)
        return self.head(F.dropout(h, 0.2, self.training))


class TaskModel(nn.Module):
    """A node's own model: shared early layers and one part per tag."""

    def __init__(self, arch, outputs, tag="own"):
        super().__init__()
        self.arch = arch
        self.trunk, tail, self.width = _parts(arch)
        self.parts = nn.ModuleDict({tag: Part(tail, self.width, outputs)})

    def add_part(self, tag, source="own", outputs=1):
        """Starts an isolated part for a new pattern group from an existing one."""
        self.parts[tag] = Part(copy.deepcopy(self.parts[source].tail), self.width, outputs).to(DEVICE)

    def new_head(self, tag, outputs=1):
        self.parts[tag].head = nn.Linear(self.width, outputs).to(DEVICE)

    def forward(self, x, tag="own"):
        return self.parts[tag](self.trunk(x))


def to_input(batch):
    x = batch.to(DEVICE, non_blocking=True).float().div_(255).sub_(MEAN).div_(STD)
    return x[:, None].expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)


def augment(x):
    """Small shifts, turns and exposure changes that keep the pattern."""
    n = len(x)
    angle = (torch.rand(n, device=x.device) - 0.5) * math.radians(16)
    scale = 1 + (torch.rand(n, device=x.device) - 0.5) * 0.2
    move = (torch.rand(n, 2, device=x.device) - 0.5) * 0.12
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    theta = torch.stack([torch.stack([cos, -sin, move[:, 0]], 1), torch.stack([sin, cos, move[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="border")
    gain = 1 + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.3
    return x * gain + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.3


_frozen = {}
COPIES = 3


@torch.inference_mode()
def frozen_features(model, images, rows, batch=512):
    """Output of the fixed early layers for a few augmented copies of each image, kept for the next training.

    Every method that trains only a last stage uses this, so all of them see the same variations.
    """
    mark = float(sum(v.double().sum() for v in model.trunk.state_dict().values()))
    key = (model.arch, mark, images.data_ptr(), hash(rows.numpy().tobytes()))
    if key not in _frozen:
        _frozen.clear()
        torch.cuda.empty_cache()
        torch.manual_seed(12345)
        out = None
        for c in range(COPIES):
            for start in range(0, len(rows), batch):
                x = augment(to_input(images[rows[start:start + batch].to(images.device)]))
                with torch.autocast(DEVICE, dtype=torch.bfloat16):
                    h = model.trunk(x)
                if out is None:
                    out = torch.empty((COPIES, len(rows), *h.shape[1:]), dtype=torch.bfloat16, device=DEVICE)
                out[c, start:start + len(h)] = h
        _frozen[key] = out
    return _frozen[key]


def fit(model, images, rows, targets, weights=None, tag="own", epochs=5, lr=3e-4, batch=128,
        train_trunk=True, seed=0, keep=True):
    """Trains on soft targets. targets and weights are (len(rows), outputs); weight 0 means unknown.

    keep: when only the last stage is trained, keep the early layers' output in memory (faster, more memory).
    """
    torch.manual_seed(seed)
    rows = torch.as_tensor(rows)
    targets = torch.as_tensor(targets, dtype=torch.float32, device=DEVICE).reshape(len(rows), -1)
    weights = torch.ones_like(targets) if weights is None else \
        torch.as_tensor(weights, dtype=torch.float32, device=DEVICE).reshape(len(rows), -1)
    model.requires_grad_(False)
    groups = [{"params": list(model.parts[tag].tail.parameters()), "lr": lr},
              {"params": list(model.parts[tag].head.parameters()), "lr": lr * 5}]
    if train_trunk:
        groups.append({"params": list(model.trunk.parameters()), "lr": lr})
    for group in groups:
        for p in group["params"]:
            p.requires_grad_(True)
    steps = max(1, len(rows) // batch) * epochs
    opt = torch.optim.AdamW(groups, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=steps + 1, pct_start=0.2)
    model.eval()
    fixed = frozen_features(model, images, rows) if keep and not train_trunk else None
    torch.manual_seed(seed)
    model.parts[tag].train()
    if train_trunk:
        model.trunk.train()
    for _ in range(epochs):
        order = torch.randperm(len(rows))
        for k in range(max(1, len(rows) // batch)):
            pick = order[k * batch:(k + 1) * batch]
            if fixed is None:
                x = augment(to_input(images[rows[pick].to(images.device)]))
                pick = pick.to(DEVICE)
            else:
                pick = pick.to(DEVICE)
                x = fixed[torch.randint(COPIES, (len(pick),), device=DEVICE), pick].clone()
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                out = model(x, tag) if fixed is None else model.parts[tag](x)
            loss = F.binary_cross_entropy_with_logits(out.float(), targets[pick], reduction="none")
            loss = (loss * weights[pick]).sum() / weights[pick].sum().clamp(min=1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            opt.step()
            plan.step()
    return model.eval()


@torch.inference_mode()
def predict(model, images, rows, tag="own", batch=512, flip_shift=False):
    """Logits as a numpy array (len(rows), outputs)."""
    model.eval()
    rows = torch.as_tensor(rows)
    out = []
    for start in range(0, len(rows), batch):
        x = to_input(images[rows[start:start + batch].to(images.device)])
        if flip_shift:
            x = augment(x)
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            out.append(model(x, tag).float())
    return torch.cat(out).cpu().numpy()


def size_in_bytes(state):
    return sum(v.numel() * v.element_size() for v in state.values())
