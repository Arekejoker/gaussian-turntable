"""One reconstruction for all angles. Weighted multiscale fitting of the complete subject.
Splits replace their parents on the same ellipsoid. No new image planes are introduced.
"""

import math

import torch
from shared import H, draw
from torch.nn import functional as F


def loss(p, o, probe=False, finest=False):
    rgb = o["rgb"]
    mask = o["mask"]
    wt = o["weight"]
    h, w = o["height"], o["width"]
    pred, a, meta = draw(p, o["E"], o["K"], w, h, grad=probe)
    bg = 0.48 if probe else torch.rand((1, 1, 3), device="cuda") * 0.82 + 0.09
    diff = pred - mask * rgb + bg * (mask - a)
    color = ((diff.square() + 0.000025).sqrt() * wt * (1 + 2 * mask)).mean()
    gx = diff[:, 1:] - diff[:, :-1]
    gy = diff[1:] - diff[:-1]
    slope = (gx.abs() * wt[:, :-1]).mean() + (gy.abs() * wt[:-1]).mean()
    # A full-subject detail constraint, including the clothing, feet, hands and face.
    L = diff.mean(2)
    lap = 4 * L[1:-1, 1:-1] - L[2:, 1:-1] - L[:-2, 1:-1] - L[1:-1, 2:] - L[1:-1, :-2]
    edge = (lap.abs() * wt[1:-1, 1:-1, 0] * mask[1:-1, 1:-1, 0]).mean()
    shape = ((a - mask).abs() * (0.65 + 0.35 * wt)).mean()
    return (
        color
        + (0.98 if not finest else 1.45) * slope
        + (0.14 if not finest else 0.36) * edge
        + 0.96 * shape
        + 0.21 * (a * (1 - a)).mean()
    ), meta


def split(p, obs, count):
    n = len(p["means"])
    for v in p.values():
        v.requires_grad_(True)
    score = torch.zeros(n, device="cuda")
    support = torch.zeros_like(score)
    for o in obs:
        err, meta = loss(p, o, probe=True)
        err.backward()
        ids = meta["gaussian_ids"].long()
        grad = meta["means2d"].absgrad.norm(dim=-1).flatten() * o["width"] * o["height"]
        score.index_add_(0, ids, grad)
        support.index_add_(0, ids, (grad > 0.001).float())
        for k, v in p.items():
            v.grad = None
    for v in p.values():
        v.requires_grad_(False)
    biggest, direction = p["scales"].max(1)
    valid = (
        (support >= 3) & (p["opacities"].sigmoid() > 0.10) & (biggest.exp() * H > 0.82)
    )
    priority = score * (support + 3).pow(-0.38) * valid
    idx = torch.topk(priority, min(count, int(valid.sum())), sorted=False).indices
    print("candidates", int(valid.sum()))
    return replace(p, idx)


def replace(p, idx):
    n = len(p["means"])
    assert len(idx) > 0
    biggest, direction = p["scales"].max(1)
    keep = torch.ones(n, dtype=torch.bool, device="cuda")
    keep[idx] = False
    # Decompose a Gaussian into two along its own longest axis. Mean and second moment match.
    s = biggest[idx, None].exp()
    u = F.one_hot(direction[idx], 3).float()
    q = F.normalize(p["quats"][idx], dim=-1)
    t = 2 * torch.linalg.cross(q[:, 1:], u)
    axis = u + q[:, 0:1] * t + torch.linalg.cross(q[:, 1:], t)
    delta = axis * s * 0.715
    psi = {k: v[idx].clone() for k, v in p.items()}
    psi["scales"] += u * math.log(math.sqrt(1 - 0.715**2))
    opacity = psi["opacities"].sigmoid()
    psi["opacities"] = torch.logit(
        (opacity * 0.77 + 0.135 * opacity.square()).clamp(0.002, 0.96)
    )
    out = {k: torch.cat([v[keep], psi[k], psi[k]], 0) for k, v in p.items()}
    nnew = len(idx)
    out["means"][-nnew:] += delta
    out["means"][-2 * nnew : -nnew] -= delta
    out["opacities"].clamp_(max=3.2)
    print("split counts", n, nnew, len(out["means"]), flush=True)
    return out
