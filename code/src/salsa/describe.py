# SALSA: An Inter-Model Teaching Mechanism and Protocol
# Published version, December 2026
# Licensed under the SALSA Research License
# Copyright © 2026 Abdullah Mohammed
"""Pattern-descriptor part of the feature module.

A network learns, on public findings only, to point at named kinds of evidence (for example
"nodular opacity"). Its output is a small map per named descriptor, so every value has a written meaning.
"""
import torch
from torch import nn
from torch.nn import functional as F

DESCRIPTORS = {
    "Atelectasis": "volume_loss_opacity", "Consolidation": "dense_opacity", "Edema": "hazy_bilateral_opacity",
    "Emphysema": "dark_overinflated_lung", "Fibrosis": "linear_scarring", "Hernia": "bowel_behind_heart",
    "Infiltration": "patchy_opacity", "Mass": "large_round_opacity", "Nodule": "small_round_opacity",
    "Pleural_Thickening": "thick_pleural_border", "Pneumonia": "focal_airspace_opacity",
}


class DescriptorNet(nn.Module):
    """Any task network with its pooled output replaced by one evidence map per descriptor."""

    def __init__(self, model, outputs):
        super().__init__()
        self.trunk, self.tail = model.trunk, model.parts["own"].tail
        self.maps = nn.Conv2d(model.width, outputs, 1)

    def evidence(self, x):
        return self.maps(self.tail(self.trunk(x)))

    def forward(self, x):
        m = self.evidence(x).flatten(2)
        return torch.logsumexp(m * 2, -1) / 2 - torch.log(torch.tensor(float(m.shape[-1]))) / 2


def train_descriptors(net, images, rows, labels, to_input, augment, epochs=6, lr=3e-4, batch=96, seed=0):
    """Trains on public images and public findings only."""
    torch.manual_seed(seed)
    rows, labels = torch.as_tensor(rows), torch.as_tensor(labels, dtype=torch.float32, device="cuda")
    steps = len(rows) // batch * epochs
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=0.2)
    net.train()
    for _ in range(epochs):
        order = torch.randperm(len(rows))
        for k in range(len(rows) // batch):
            pick = order[k * batch:(k + 1) * batch]
            x = augment(to_input(images[rows[pick].to(images.device)]))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(x)
            loss = F.binary_cross_entropy_with_logits(out.float(), labels[pick.to("cuda")])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
    return net.eval()
