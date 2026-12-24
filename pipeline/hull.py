"""Fit intrinsics on downsampled masks or carve a full-resolution initial scene."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

work = (
    Path(
        os.environ.get("GAUSSIAN_WORK", Path(__file__).resolve().parents[1] / "work")
    ).resolve()
    / "turntable"
)
root = work.parent
out = work / "scene"
out.mkdir(exist_ok=True)
build_scene = __name__ == "__main__" and sys.argv[1:] == ["build"]
sel = json.loads(
    (root / ("refined.json" if build_scene else "angles.json")).read_text()
)
sequence = sorted(sel["training"], key=lambda r: r["frame"])


def files(s):
    name = f"{s['frame']:06d}.png"
    return dict(image=str(root / "frames" / name), mask=str(root / "masks" / name))


views = [files(s) for s in sequence]
frames = np.array([s["frame"] for s in sequence])
yaw = np.array([s["yaw"] for s in sequence])
assert len(np.unique(frames)) == 48 and not set(frames).intersection(
    s["frame"] for s in sel["validation"]
)
H, W = 1792, 896


def rotations(yaw, pitch):
    a = np.deg2rad(yaw)
    c, s = np.cos(a), np.sin(a)
    r = np.zeros((len(yaw), 3, 3))
    r[:, 0, 0] = c
    r[:, 0, 2] = s
    r[:, 1, 1] = 1
    r[:, 2, 0] = -s
    r[:, 2, 2] = c
    c, s = np.cos(np.deg2rad(pitch)), np.sin(np.deg2rad(pitch))
    return r @ np.array([[1.0, 0, 0], [0, c, s], [0, -s, c]])


def camera(v, r, f, dx):
    C = np.eye(4)
    C[:3, :3] = r
    C[:3, 3] = -r[:, 2] * (f / H)
    return dict(**v, c2w=C.tolist(), K=[[f, 0, W / 2 + dx], [0, f, H / 2], [0, 0, 1]])


def init():
    torch.ones(1, device="cuda")
    global masks, images, n, M, ii
    masks = np.stack([np.asarray(Image.open(v["mask"])) > 127 for v in views])
    images = np.stack(
        [np.asarray(Image.open(v["image"]).convert("RGB")) for v in views]
    )
    n = len(views)
    M = torch.as_tensor(masks.reshape(n, -1), device="cuda")
    ii = torch.arange(n, device="cuda")[:, None]


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def projection(pts, f):
    q = pts @ Rt
    z = q[:, :, 2] + f
    xy = (q[:, :, :2] * (f / z[:, :, None]) + gpu([W / 2 + dx, H / 2])).long()
    uv = xy[:, :, 1] * W + xy[:, :, 0]
    valid = (
        (xy[:, :, 0] >= 0) & (xy[:, :, 0] < W) & (xy[:, :, 1] >= 0) & (xy[:, :, 1] < H)
    )
    return uv.clamp(0, W * H - 1), z, valid


def hull(f, step):
    axes = [
        torch.arange(-d, d + 1, step, device="cuda", dtype=torch.float32)
        for d in (434, 896, 434)
    ]
    xyz = torch.cartesian_prod(*axes)
    blocks = []
    for block in xyz.split(45000):
        uv, z, valid = projection(block, f)
        count = (M[ii, uv] & valid).sum(0)
        blocks.append(count >= n - max(2, round(n * 0.075)))
    keep = torch.cat(blocks)
    shape = tuple(len(v) for v in axes)
    inside = keep.view(1, 1, *shape)
    surface = inside & (torch.nn.functional.max_pool3d((~inside).float(), 3, 1, 1) > 0)
    return xyz[surface.reshape(-1)]


def evaluate(f, step, save=False):
    pts = hull(f, step)
    projected = torch.zeros((n, W * H), device="cuda", dtype=torch.bool)
    pixels, z, valid = projection(pts, f)
    projected[ii, pixels] = True
    projected = (
        torch.nn.functional.max_pool2d(
            projected.view(n, 1, H, W).float(), step + 1, 1, step // 2
        ).view(n, -1)
        > 0
    )
    iou = ((projected & M).sum(1) / (projected | M).sum(1)).cpu().numpy()
    print(
        "f",
        f,
        "dx",
        dx,
        "step",
        step,
        "points",
        len(pts),
        "IoU",
        round(float(iou.mean()), 4),
        round(float(iou.min()), 4),
    )
    if save:
        # For each surface point choose colors at the smallest depth from cameras
        # that see it on their z-buffer, to reduce background bleed.
        zmin = torch.full((n, W * H), float("inf"), device="cuda")
        zmin.scatter_reduce_(1, pixels, z, reduce="amin")
        visible = (z <= zmin[ii, pixels] + step) & M[ii, pixels] & valid
        score = torch.where(visible, z, torch.inf)
        best = score.argmin(0)
        ok = visible.any(0)
        px = pixels[best, torch.arange(len(pts), device="cuda")]
        rgb = images.reshape(n, -1, 3)[best[ok].cpu().numpy(), px[ok].cpu().numpy()]
        points = pts[ok].cpu().numpy() / H
        np.savez_compressed(
            out / "initial_points.npz",
            points=points,
            colors=rgb.astype(np.float32) / 255,
        )
        dataset = [camera(v, r, f, dx) for v, r in zip(views, R)]
        hold = sel["validation"]
        check = [
            camera(files(s), r, f, dx)
            for s, r in zip(hold, rotations([s["yaw"] for s in hold], pitch))
        ]
        for name, cams in [("dataset", dataset), ("validation", check)]:
            (out / f"{name}.json").write_text(json.dumps(dict(views=cams), indent=2))
        (out / "report.json").write_text(
            json.dumps(
                dict(
                    pitch=pitch,
                    focal_px=f,
                    offset_px=dx,
                    views=n,
                    points=len(points),
                    frames=frames.tolist(),
                    yaw=yaw.tolist(),
                    iou=iou.tolist(),
                ),
                indent=2,
            )
        )
    return iou.mean()


def test(f, p, step=10, save=False, x=-4):
    global R, Rt, pitch, dx
    pitch = p
    dx = x
    R = rotations(yaw, pitch)
    Rt = gpu(R)
    print("pitch", pitch, end=" ")
    return evaluate(f, step, save)


if build_scene:
    f, p, x = json.loads((work / "choice.json").read_text())
    init()
    score = test(f, p, step=2, save=True, x=x)
    if not score > 0.89:
        raise ValueError("Low silhouette agreement")
    extra = sel["extra"]
    cams = [
        camera(files(s), r, f, x)
        for s, r in zip(extra, rotations([s["yaw"] for s in extra], p))
    ]
    (work / "extra.json").write_text(json.dumps(cams, indent=2))
    print("Extra", len(cams), "held-out", len(sel["validation"]))

elif __name__ == "__main__":
    init()
    H, W = 448, 224
    masks = masks[:, 2::4, 2::4].copy()
    M = torch.as_tensor(masks.reshape(n, -1), device="cuda")

    def hull_small(f, step):
        axes = [
            torch.arange(-d, d + 1, step, device="cuda", dtype=torch.float32)
            for d in (108, 224, 108)
        ]
        xyz = torch.cartesian_prod(*axes)
        blocks = []
        for block in xyz.split(45000):
            uv, z, valid = projection(block, f)
            blocks.append((M[ii, uv] & valid).sum(0) >= n - 4)
        inside = torch.cat(blocks).view(1, 1, *(len(v) for v in axes))
        surface = inside & (
            torch.nn.functional.max_pool3d((~inside).float(), 3, 1, 1) > 0
        )
        return xyz[surface.reshape(-1)]

    hull = hull_small

    def score(row):
        f, p, x = row
        return float(test(f / 4, p, step=2, x=x / 4))

    f, p, x = max(
        [
            (f, p, -4)
            for f in (4200, 5800, 7600, 10000, 15000, 25000)
            for p in (0, 2, 4, 6, 8)
        ],
        key=score,
    )
    f, p, x = max([(f, p, x) for x in range(-14, 11, 2)], key=score)
    f, p, x = max(
        [(f + t, p + j, x) for t in (-1000, 0, 1000) for j in (-1.0, 0.0, 1.0)],
        key=score,
    )
    print("CHOSEN", f, p, x)
    (work / "choice.json").write_text(json.dumps([f, p, x]))
