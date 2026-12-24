"""Fit bidirectional, spatially regularized offsets for observations, not model geometry.
All flows are discarded at export. No body-part masks or reference synthesis.
"""

import time

import cv2 as cv
import numpy as np
import plyio as pk
import torch
from shared import (
    H,
    T,
    W,
    bgr,
    data,
    grid,
    no,
    pre,
    raster,
    resample,
    root,
    sha,
    size,
    training,
    write,
)
from torch.nn import functional as F

folder = root / "observations"
folder.mkdir(exist_ok=True)


def solve(src, tgt):
    # Optimize both directions, coarse to fine, in units of full resolution pixels.
    inputs = torch.stack([src, tgt]).permute(0, 3, 1, 2).contiguous()
    h, w = inputs.shape[2:]
    norm = T([2 / w, 2 / h])
    flow = torch.zeros(2, 2, 1, 1, device="cuda")
    for down, step, iters, lr in [
        (4, 40, 30, 1.45),
        (2, 18, 18, 0.60),
        (2, 9, 13, 0.29),
        (1, 6, 7, 0.16),
    ]:
        a = F.avg_pool2d(inputs, down, down) if down != 1 else inputs
        b = a.flip(0)
        dims = a.shape[2:]
        unit = grid(*dims)[None]
        shape = (round(h / step), round(w / step))
        field = torch.nn.Parameter(size(flow, shape))
        opt = torch.optim.Adam([field], lr=lr, fused=True)
        for j in range(iters):
            if j == int(iters * 0.7):
                opt.param_groups[0]["lr"] = lr * 0.36
            uv = size(field, dims).permute(0, 2, 3, 1) * norm + unit
            res = resample(b, uv) - a
            # Robust RGBA penalty. Smooth local deformations, stop folding at occlusions.
            ddx = (field[..., 1:] - field[..., :-1]) / step
            ddy = (field[:, :, 1:] - field[:, :, :-1]) / step
            reg = (
                ddx.square().mean() + ddy.square().mean()
            ) * 0.078 + 0.000011 * field.square().mean()
            err = torch.sqrt(res.square() + 0.018**2).mean()
            obj = err + reg
            opt.zero_grad(set_to_none=True)
            obj.backward()
            opt.step()
        flow = field.detach().clamp(-20, 20)
    return size(flow, (h, w))


def alignment(model, v, debug):
    img, mask = data(v)
    E, K = np.linalg.inv(v["c2w"]), v["K"]
    with torch.no_grad():
        pred, alpha = raster(model, E, K, W, H)
        raw = torch.cat(
            [
                img * mask[..., None] + 0.48 * (1 - mask[..., None]),
                mask[..., None] * 0.72,
            ],
            -1,
        )
        ref = torch.cat([pred, alpha[..., None] * 0.72], -1)
        ys, xs = torch.where((mask > 0.01) | (alpha > 0.05))
        x0 = max(0, (int(xs.min()) - 40) // 16 * 16)
        x1 = min(W, (int(xs.max()) + 56) // 16 * 16)
        y0 = max(0, (int(ys.min()) - 40) // 16 * 16)
        y1 = min(H, (int(ys.max()) + 56) // 16 * 16)
        roi = np.s_[y0:y1, x0:x1]
        h, w = y1 - y0, x1 - x0
    flow = solve(ref[roi], raw[roi])
    with torch.no_grad():
        uv = grid(h, w) + flow[0].permute(1, 2, 0) * T([2 / w, 2 / h])
        reverse = resample(flow[1:2], uv[None])[0]
        cycle = (reverse + flow[0]).norm(dim=0)
        q = flow[0].norm(dim=0)
        # Retain a regular, near-identity mapping at fine scale. Integrate only the visible support.
        dx, dy = flow[0]
        det = (1 + dx[:-1, 1:] - dx[:-1, :-1]) * (1 + dy[1:, :-1] - dy[:-1, :-1]) - (
            dx[1:, :-1] - dx[:-1, :-1]
        ) * (dy[:-1, 1:] - dy[:-1, :-1])
        J = torch.ones_like(q)
        J[:-1, :-1] = det
        conf = (1 / (1 + (cycle / 1.6) ** 2)) * (1 / (1 + ((J - 1) / 0.52) ** 2))
        conf = conf * (J > 0.10)

        def moved(t):
            return (
                resample(t.permute(2, 0, 1)[None], uv[None], "bicubic")[0]
                .permute(1, 2, 0)
                .clamp(0, 1)
            )

        z = moved(raw[roi])
        valid = (ref[roi][..., 3] > 0.35) | (raw[roi][..., 3] > 0.35)

        def err(a):
            return float(abs(a - ref[roi])[valid].mean() * 255)

        before, after = err(raw[roi]), err(z)
        if after > before:
            raise RuntimeError(f"unstable frame {no(v)} {before} -> {after}")
        stats = dict(
            frame=no(v),
            before=before,
            after=after,
            mean_conf=float(conf[valid].mean()),
            low=float((conf[valid] < 0.3).float().mean()),
            folded=float((J[valid] <= 0).float().mean()),
            mean_flow_px=q[valid].mean().item(),
        )
        # Only store training-time offsets and their reliability. Do not replace the source PNGs.
        rec = torch.cat([flow[0], conf[None]], 0).half().cpu()
        torch.save(
            dict(crop=(x0, x1, y0, y1), field=rec, stats=stats),
            folder / f"{no(v):03}.pt",
        )
        if debug:
            box = np.s_[:430]
            cv.imwrite(
                str(root / f"align-{no(v)}.png"),
                np.hstack([bgr(i[box][:, :, :3]) for i in [raw[roi], ref[roi], z]]),
            )
        return stats


if __name__ == "__main__":
    model = pk.params(pre)
    t0 = time.time()
    views = training()
    rows = []
    for j, v in enumerate(views):
        path = folder / f"{no(v):03}.pt"
        if path.exists():
            a = torch.load(path, weights_only=True, map_location="cpu")["stats"]
        else:
            a = alignment(model, v, no(v) in [0, 17, 25, 33, 93, 98, 112])
        rows.append(a)
        if j % 10 == 0:
            print(j, round(time.time() - t0, 1), a, flush=True)
    write(root / "alignment.json", dict(input_sha=sha(pre), rows=rows))
    print(
        "complete",
        round(time.time() - t0, 1),
        {k: np.mean([a[k] for a in rows]) for k in rows[0]},
    )
