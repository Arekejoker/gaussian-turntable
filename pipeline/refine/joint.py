"""Whole-subject bundle constraints from raw source tracks, with robust static 3DGS fitting."""

import cv2 as cv
import numpy as np
import torch
from shared import T, data, grid, no, project_camera, resample, root
from torch.nn import functional as F


def observations(views, constrained=False):
    tracks = np.load(root / "tracks.npz")
    out = []
    for j, v in enumerate(views):
        entry = torch.load(
            root / "observations" / f"{no(v):03}.pt",
            map_location="cpu",
            weights_only=True,
        )
        x0, x1, y0, y1 = entry["crop"]
        h, w = y1 - y0, x1 - x0
        px = tracks[str(no(v))]
        E, K = project_camera(v)
        K[0, 2] -= x0
        K[1, 2] -= y0
        # Rasterize an observation of each reliable 3D point in this view, in native pixel units.
        observed = px[:, 2:4] - px[:, :2]
        uv = px[:, :2] - [x0, y0]
        i, k = uv.astype(int).T
        keep = (i >= 0) & (i < w) & (k >= 0) & (k < h)
        i, k, observed = i[keep], k[keep], observed[keep]
        score = px[keep, 4, None]

        def interpolate(s, sigma):
            xy = np.zeros((h, w, 3), "f")
            np.add.at(xy, (k, i), np.hstack([observed * s, s]))
            a = cv.GaussianBlur(xy, (0, 0), sigma)
            return a[:, :, :2] / np.maximum(a[:, :, 2:], 0.0000001), a[:, :, 2:]

        smooth, dense = interpolate(score, 9)
        difference = np.linalg.norm(observed - smooth[k, i], axis=1, keepdims=True)
        precise, den = interpolate(score / (1 + (difference / 2.6) ** 2), 5.3)
        guide = T(0.29 * smooth + 0.71 * precise)
        support = T(den / (den + 0.005))
        field = entry["field"].float().cuda()
        flow = field[:2].permute(1, 2, 0)
        conf = field[2:3].permute(1, 2, 0)
        conflict = torch.linalg.norm(guide - flow, dim=-1, keepdim=True)
        blend = support * (0.68 + 0.29 * (1 - conf))
        if constrained:
            blend = support * (0.32 + 0.18 * (1 - conf)) / (1.0 + (conflict / 3.3) ** 2)
        fwd = flow + (guide - flow) * blend
        if constrained:
            # Bound the complete correspondence vector, not each component independently.
            length = fwd.norm(dim=-1, keepdim=True).clamp_min(0.0001)
            fwd *= 6 * torch.tanh(length / 6) / length
        # Control spurious high deformation at the outline; do not learn transparent pixels as pigment.
        intensity = conf * (1 - blend) + blend * (1.0 / (1 + (conflict / 6) ** 2))
        img, alpha = data(v)
        m = alpha[y0:y1, x0:x1]
        uv = grid(h, w) + fwd * T([2 / w, 2 / h])
        rgba = torch.cat([img[y0:y1, x0:x1], m[..., None]], 2)
        t = (
            resample(rgba.permute(2, 0, 1)[None], uv[None], "bicubic")[0]
            .permute(1, 2, 0)
            .clamp_(0, 1)
        )
        rgb = t[:, :, :3].contiguous()
        mask = ((t[:, :, 3:4] - 0.20) / 0.60).clamp_(0, 1)
        weight = 0.34 + 0.66 * intensity
        # Use local image variation to prioritize detail independently of where on the subject it occurs.
        gray = rgb.mean(2)
        variation = (gray - F.avg_pool2d(gray[None, None], 5, 1, 2)[0, 0]).abs() * mask[
            :, :, 0
        ]
        detail = F.avg_pool2d(variation[None, None], 7, 1, 3)[0, 0]
        weight = weight * (1.0 + (detail[..., None] * 25.0).clamp(0, 1.7))
        if constrained:
            weight = (0.24 + 0.76 * intensity) * (
                1.0 + (detail[..., None] * 21.0).clamp(0, 1.35)
            )
        out.append(
            dict(
                frame=no(v),
                rgb=rgb,
                mask=mask,
                weight=weight,
                E=E,
                K=K,
                width=w,
                height=h,
            )
        )
        if j % 17 == 0:
            print(
                "tracks",
                no(v),
                len(px),
                "median shift",
                round(fwd[m > 0.8].norm(dim=-1).median().item(), 3),
            )
    return out
