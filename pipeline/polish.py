"""Refine a fixed 3DGS turntable against locally registered observations.

Displacements exist only in the training loss. The exported PLY uses the same
static 3D Gaussian format as the input and requires no frame images at runtime.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat.rendering import rasterization
from PIL import Image


def register(rgb, mask, pred, alpha, limit):
    """Fit bounded pixel offsets for mild, nonrigid variation in a generated turn."""
    h, w = mask.shape

    def guide(color, opacity):
        luma = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)
        # A separate silhouette signal keeps skin visible against a light background.
        return np.clip(255 * ((0.18 + 0.72 * luma) * opacity), 0, 255).astype("uint8")

    src = guide(rgb, mask)
    ref = guide(pred / np.maximum(alpha[..., None], 0.15), alpha)
    flow = cv2.calcOpticalFlowFarneback(ref, src, None, 0.5, 4, 39, 5, 7, 1.5, 0)
    flow = cv2.GaussianBlur(flow, (0, 0), 4)
    # Clip displacement by magnitude; smooth registration across edges.
    flow *= np.minimum(
        1.0, limit / np.maximum(np.linalg.norm(flow, axis=2, keepdims=True), 0.001)
    )
    yy, xx = np.indices((h, w), dtype=np.float32)
    return np.stack((xx, yy), 2) + flow


def project(p, E, K, width, height):
    r, a, _ = rasterization(
        means=p["means"],
        quats=p["quats"],
        scales=p["scales"].exp(),
        opacities=p["opacities"].sigmoid(),
        colors=torch.cat([p["sh0"], p["shN"]], 1),
        sh_degree=3,
        viewmats=E,
        Ks=K,
        width=width,
        height=height,
        packed=True,
        near_plane=0.001,
        far_plane=100.0,
    )
    return r[0], a[0]


def training_views(train, settings, extra=None):
    """Carry supplemental views through refinements without changing orbit order."""
    views = json.loads((train / "dataset.json").read_text())["views"]
    if extra is None and (train / "extra.json").is_file():
        extra = train / "extra.json"
    if extra is not None:
        supplement = json.loads(extra.read_text())
        if not isinstance(supplement, list):
            raise ValueError("Expected a list of supplemental views")
        views.extend(supplement)
    expected = settings.get("training_views", 0)
    if len(views) < expected:
        raise ValueError(
            f"Only {len(views)} of {expected} training views found. Restore extra.json or pass --extra."
        )
    images = {Path(v["image"]).resolve() for v in views}
    if len(images) != len(views):
        raise ValueError("Duplicate training images in dataset.json or extra.json")
    if settings.get("scene"):
        validation = Path(settings["scene"]) / "validation.json"
        if validation.is_file():
            held = json.loads(validation.read_text())["views"]
            if any(Path(v["image"]).resolve() in images for v in held):
                raise ValueError("Training images overlap the validation set")
    return views, extra


def refine(train, dest, steps, limit, extra=None):
    torch.ones(1, device="cuda")
    settings = json.loads((train / "settings.json").read_text())
    views, extra = training_views(train, settings, extra)
    path = train / f"params_{settings['steps'] - 1}.pt"
    initial = torch.load(path, weights_only=True, map_location="cpu")
    marker = dest / "settings.json"
    if marker.exists():
        previous = json.loads(marker.read_text())
        if (
            previous["steps"] != steps // 2
            or Path(previous["source"]) != train.resolve()
        ):
            raise FileExistsError(f"Completed or unrelated stage in {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(train / "dataset.json", dest / "dataset.json")
    torch.manual_seed(712)
    cv2.setNumThreads(4)
    poses = torch.tensor([v["c2w"] for v in views], device="cuda", dtype=torch.float32)
    E = torch.linalg.inv(poses)
    K = torch.tensor([v["K"] for v in views], device="cuda", dtype=torch.float32)
    p = {k: v.cuda() for k, v in initial.items()}
    inputs = []
    stats = []
    t0 = time.time()
    with torch.no_grad():
        for i, v in enumerate(views):
            rgb = (
                np.asarray(Image.open(v["image"]).convert("RGB"), dtype=np.float32)
                / 255
            )
            m = np.asarray(Image.open(v["mask"]).convert("L"), dtype=np.float32) / 255
            h, w = m.shape
            if rgb.shape[:2] != (h, w) or (i and inputs[0][0].shape[:2] != (h, w)):
                raise ValueError("Expected equal frame, mask and camera sizes")
            r, a = project(p, E[i : i + 1], K[i : i + 1], w, h)
            opacity = a[..., 0].cpu().numpy()
            coords = register(rgb, m, r.cpu().numpy(), opacity, limit)
            target = cv2.remap(np.dstack((rgb, m)), coords, None, cv2.INTER_LINEAR)
            y, x = np.indices(m.shape, dtype=np.float32)
            dist = np.linalg.norm(coords - np.stack((x, y), 2), axis=2)
            stats.append(
                {
                    "frame": Path(v["image"]).stem,
                    "p95": float(np.percentile(dist[m > 0.5], 95)),
                    "before": float(np.abs(opacity - m).mean()),
                    "after": float(np.abs(opacity - target[..., 3]).mean()),
                }
            )
            if stats[-1]["after"] > stats[-1]["before"]:
                target = np.dstack((rgb, m))
            obs = torch.as_tensor(target, device="cuda")
            # Keep antialiasing but reduce the broad semi-transparent mask transition.
            mask = ((obs[..., 3:4] - 0.22) / 0.56).clamp(0, 1)
            inputs.append((obs[..., :3], mask))
            if i % 12 == 0:
                print("registered", i, stats[-1], flush=True)
    (dest / "registration.json").write_text(json.dumps(stats, indent=2))
    with torch.no_grad():
        if extra:
            # Suppress loose splats with inconsistent silhouette support.
            votes = torch.zeros(len(p["means"]), device="cuda")
            for i, (_, mask) in enumerate(inputs):
                xyz = p["means"] @ E[i, :3, :3].T + E[i, :3, 3]
                uvz = xyz @ K[i].T
                x, y = (uvz[:, :2] / uvz[:, 2:].clamp_min(0.001)).long().T
                votes += (
                    (mask[y.clamp(0, h - 1), x.clamp(0, w - 1), 0] > 0.25)
                    & (x >= 0)
                    & (x < w)
                    & (y >= 0)
                    & (y < h)
                    & (xyz[:, 2] > 0)
                )
            # Reduce support gradually near the visual hull. Points may recover during fitting.
            support = votes / len(inputs)
            p["opacities"] -= ((0.89 - support) * 28).clamp(0, 7)
            p["scales"] -= ((0.90 - support) * 2).clamp(0, 0.46)[:, None]
            shutil.copyfile(extra, dest / "extra.json")
    p = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in p.items()})
    rates = {
        "means": 1.1e-5,
        "scales": 0.003,
        "quats": 0.0015,
        "opacities": 0.048,
        "sh0": 0.005,
        "shN": 0.0007,
    }
    opt = torch.optim.Adam(
        [{"params": [p[k]], "lr": lr} for k, lr in rates.items()], eps=1e-15
    )
    schedule = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.13 ** (1 / steps))
    # Equal coverage across camera poses, including both sides of the front seam.
    order = []
    counts = [0] * len(views)
    for s in range(steps):
        if not order:
            order = torch.randperm(len(views)).tolist()
        i = order.pop()
        rgb, m = inputs[i]
        r, a = project(p, E[i : i + 1], K[i : i + 1], w, h)
        bg = torch.rand((1, 1, 3), device="cuda") * 0.65
        error = r + bg * (1 - a) - (rgb * m + bg * (1 - m))
        weight = 1.0 + 2.5 * m
        # Match edges with a gradient term and discourage broad, translucent halos.
        edge = (error[1:] - error[:-1]).abs().mean() + (
            error[:, 1:] - error[:, :-1]
        ).abs().mean()
        loss = (
            (error.abs() * weight).mean()
            + 0.75 * edge
            + 0.65 * (a - m).abs().mean()
            + 0.17 * (a * (1 - a)).mean()
        )
        if s % 100 == 0:
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            print(s, round(loss.item(), 6), round(time.time() - t0, 1), flush=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        counts[i] += 1
        schedule.step()
        with torch.no_grad():
            p["scales"].clamp_(-9.2, -4.3)
        if s + 1 in {steps, steps // 2}:
            (dest / "samples.json").write_text(
                json.dumps(
                    {v["image"]: count for v, count in zip(views, counts)}, indent=2
                )
            )
            torch.save(
                {k: v.detach().cpu() for k, v in p.items()}, dest / f"params_{s}.pt"
            )
            if s + 1 < steps:
                continue
            info = dict(
                settings,
                steps=s + 1,
                source=str(train.resolve()),
                source_steps=settings["steps"],
                sh_degree=3,
                seed=712,
                training_views=len(views),
                max_registration_px=limit,
                pose_optimization=False,
            )
            pending = dest / "settings.json.tmp"
            pending.write_text(json.dumps(info, indent=2))
            pending.replace(marker)
    print("finished", time.time() - t0, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("train", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--steps", type=int, default=2400)
    cli.add_argument("--limit", type=float, default=18.0)
    cli.add_argument(
        "--extra",
        type=Path,
        help="Supplemental training views. Defaults to the checkpoint's extra.json.",
    )
    args = cli.parse_args()
    if args.steps < 2 or args.limit <= 0:
        cli.error("Invalid steps or displacement limit")
    refine(**vars(args))
