"""Fit masked 3D Gaussians with foreground-weighted L1, SSIM and silhouette loss."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gsplat.exporter import export_splats
from gsplat.rendering import rasterization
from gsplat.strategy import MCMCStrategy
from PIL import Image
from scipy.spatial import cKDTree


def ssim(x, y, radius=5):
    """Gaussian-window SSIM in [0,1]; x,y are (H,W,3) in [0,1]."""
    win = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    g = torch.exp(-(win**2) / (2 * 1.5**2))
    g = (g / g.sum())[:, None] * (g / g.sum())[None, :]
    k = g.expand(3, 1, 2 * radius + 1, 2 * radius + 1)
    x = x.permute(2, 0, 1)[None]
    y = y.permute(2, 0, 1)[None]
    mx = F.conv2d(x, k, padding=radius, groups=3)
    my = F.conv2d(y, k, padding=radius, groups=3)
    vx = F.conv2d(x * x, k, padding=radius, groups=3) - mx * mx
    vy = F.conv2d(y * y, k, padding=radius, groups=3) - my * my
    cxy = F.conv2d(x * y, k, padding=radius, groups=3) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / (
        (mx * mx + my * my + c1) * (vx + vy + c2)
    )
    return s.mean().clamp(0, 1)


p = argparse.ArgumentParser()
p.add_argument("--scene", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--steps", type=int, default=15000)
p.add_argument("--size", type=int, default=768)
p.add_argument("--cap", type=int, default=300000)
p.add_argument("--pose-opt", action="store_true")
p.add_argument("--ssim-weight", type=float, default=0.25)
p.add_argument("--mask-dilate", type=int, default=3)
p.add_argument("--warm", type=Path, help="initialize Gaussians from model weights")
p.add_argument("--resume", action="store_true")
p.add_argument("--chunk", type=int, help="stop cleanly after this many steps")
args = p.parse_args()

if args.chunk is not None and args.chunk <= 0:
    p.error("chunk must be positive")
if (args.out / "latest.pt").exists() and not args.resume:
    p.error("Output already has a checkpoint. Use --resume or a fresh directory.")
args.out.mkdir(exist_ok=True, parents=True)
torch.ones(1, device="cuda")
torch.manual_seed(123)
data = json.loads((args.scene / "dataset.json").read_text())

ims, masks, Ks, Cs = [], [], [], []
if args.steps < 1 or args.size < 64 or args.cap < 1000:
    p.error("Expected positive steps, size >=64 and cap >=1000")
with Image.open(data["views"][0]["image"]) as first:
    src_w, src_h = first.size
W, H = round(src_w * args.size / src_h), args.size
boxes = []
for v in data["views"]:
    im = Image.open(v["image"]).convert("RGB")
    mk = Image.open(v["mask"]).convert("L")
    if im.size != mk.size:
        raise ValueError(f"Mask mismatch for {v['image']}")
    K = np.array(v["K"], dtype=np.float64)
    K[0] *= W / im.width
    K[1] *= H / im.height
    im = im.resize((W, H), Image.Resampling.LANCZOS)
    mk = mk.resize((W, H), Image.Resampling.LANCZOS)
    box = mk.point(lambda x: 255 if x > 127 else 0).getbbox()
    if box is None:
        raise ValueError(f"Empty mask: {v['mask']}")
    boxes.append(box)
    ims.append(np.array(im, dtype=np.float32) / 255.0)
    masks.append(np.array(mk, dtype=np.float32) / 255.0)
    Ks.append(K)
    Cs.append(v["c2w"])

images = torch.tensor(np.array(ims), device="cuda", dtype=torch.float32)
alpha = torch.tensor(np.array(masks), device="cuda", dtype=torch.float32)[..., None]
if args.mask_dilate > 0:
    w = F.max_pool2d(
        alpha.permute(0, 3, 1, 2),
        args.mask_dilate * 2 + 1,
        stride=1,
        padding=args.mask_dilate,
    ).permute(0, 2, 3, 1)
else:
    w = alpha
K = torch.tensor(np.array(Ks), device="cuda", dtype=torch.float32)
C = torch.tensor(np.array(Cs), device="cuda", dtype=torch.float32)
E = torch.linalg.inv(C)

init = np.load(args.scene / "initial_points.npz")
points, rgb = init["points"], init["colors"]
center = np.median(points, axis=0)
radius = float(np.quantile(np.linalg.norm(points - center, axis=1), 0.95))
valid = np.linalg.norm(points - center, axis=1) < radius * 1.7
points, rgb = points[valid], rgb[valid]
_, ids = np.unique(np.round(points / (radius * 0.003)), axis=0, return_index=True)
points, rgb = points[ids], rgb[ids]
if len(points) > args.cap:
    subset = np.random.default_rng(123).choice(len(points), args.cap, replace=False)
    points, rgb = points[subset], rgb[subset]
dist, _ = cKDTree(points).query(points, k=4)
scales = np.sqrt((dist[:, 1:] ** 2).mean(axis=1)).clip(radius * 0.001, radius * 0.03)
N = len(points)


def t(x):
    return torch.tensor(x, dtype=torch.float32, device="cuda")


params = torch.nn.ParameterDict(
    {
        "means": torch.nn.Parameter(t(points)),
        "scales": torch.nn.Parameter(t(np.log(scales[:, None].repeat(3, axis=1)))),
        "quats": torch.nn.Parameter(t(np.tile([1.0, 0, 0, 0], (N, 1)))),
        "opacities": torch.nn.Parameter(t(np.full(N, -2.1972246))),
        "sh0": torch.nn.Parameter(t((rgb[:, None, :] - 0.5) / 0.28209479177387814)),
        "shN": torch.nn.Parameter(torch.zeros(N, 15, 3, device="cuda")),
    }
)
start = 0
saved = None
checkpoint = args.out / "latest.pt"
if args.resume:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    start = saved["step"]
    previous = json.loads((args.out / "settings.json").read_text())
    if Path(previous["scene"]).resolve() != args.scene.resolve() or any(
        previous[k] != v
        for k, v in dict(
            steps=args.steps,
            size=args.size,
            cap=args.cap,
            ssim_weight=args.ssim_weight,
            mask_dilate=args.mask_dilate,
            pose_optimization=args.pose_opt,
        ).items()
    ):
        p.error("Use the original scene and training options for --resume")
    weights = saved["params"]
elif args.warm:
    weights = torch.load(args.warm, map_location="cpu", weights_only=True)
if args.resume or args.warm:
    params = torch.nn.ParameterDict(
        {k: torch.nn.Parameter(v.cuda()) for k, v in weights.items()}
    )
    N = len(params["means"])
    if N > args.cap:
        p.error("cap is below the number of input Gaussians")
lrs = dict(
    means=1.6e-4 * radius,
    scales=0.005,
    quats=0.001,
    opacities=0.05,
    sh0=0.0025,
    shN=0.000125,
)
opts = {k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15) for k, lr in lrs.items()}
scheduler = torch.optim.lr_scheduler.ExponentialLR(
    opts["means"], gamma=0.05 ** (1 / args.steps)
)
strategy = MCMCStrategy(
    cap_max=args.cap,
    noise_lr=100.0,
    refine_start_iter=200,
    refine_stop_iter=int(args.steps * 0.8),
    refine_every=100,
)
strategy.check_sanity(params, opts)
state = strategy.initialize_state()
twists = torch.nn.Parameter(torch.zeros(len(ims), 6, device="cuda"))
pose_optimizer = torch.optim.Adam([twists], lr=2e-5)


def corrected_E(j):
    if not args.pose_opt:
        return E[j : j + 1]
    d = twists[j] * (0 if j == 0 else 1)
    x, y, z = d[:3].unbind()
    zero = x * 0
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
    rot = torch.matrix_exp(skew)
    top = torch.cat((rot @ E[j, :3, :3], (rot @ E[j, :3, 3] + d[3:])[:, None]), 1)
    return torch.cat((top, E[j, 3:]), 0)[None]


(args.out / "settings.json").write_text(
    json.dumps(
        dict(
            scene=str(args.scene.resolve()),
            steps=args.steps,
            size=args.size,
            radius=float(radius),
            initial_points=previous["initial_points"] if saved else N,
            cap=args.cap,
            pose_optimization=args.pose_opt,
            ssim_weight=args.ssim_weight,
            mask_dilate=args.mask_dilate,
            seed=123,
        ),
        indent=2,
    )
)
print(
    f"Train {len(ims)} views, {args.size}px, {N} init points, radius={radius:.4f}",
    flush=True,
)
t0 = time.time()

if saved:
    for k, opt in opts.items():
        opt.load_state_dict(saved["opts"][k])
    scheduler.load_state_dict(saved["scheduler"])
    twists.data.copy_(saved["twists"])
    pose_optimizer.load_state_dict(saved["pose_optimizer"])
    torch.set_rng_state(saved["rng"])
    torch.cuda.set_rng_state(saved["cuda_rng"])
stop = min(args.steps, start + args.chunk) if args.chunk else args.steps
for step in range(start, stop):
    i = torch.randint(len(ims), (1,)).item()
    renders, alphas, info = rasterization(
        means=params["means"],
        quats=params["quats"],
        scales=params["scales"].exp(),
        opacities=params["opacities"].sigmoid(),
        colors=torch.cat((params["sh0"], params["shN"]), 1),
        viewmats=corrected_E(i),
        Ks=K[i : i + 1],
        width=W,
        height=H,
        sh_degree=min(step // 500, 3),
        near_plane=0.001,
        far_plane=100.0,
        backgrounds=None,
        packed=True,
    )
    m = alpha[i]
    weight = w[i]
    bg = torch.rand(1, 3, device="cuda") * 0.5
    target = images[i] * m + bg[:, None, :] * (1 - m)
    composite = renders[0] + bg[:, None, :] * (1 - alphas[0])

    diff = (composite - target).abs().mean(-1, keepdim=True)
    fg = (diff * weight).sum() / (weight.sum() + 1e-6)
    outside = (diff * (1 - weight)).sum() / ((1 - weight).sum() + 1e-6)
    silhouette = (alphas[0] - m).abs().mean()

    # structure term on the person only: crop to the mask box so the flat
    # background cannot dominate the statistic
    x0, y0, x1, y1 = boxes[i]
    ssim_term = 1 - ssim(
        composite[y0:y1, x0:x1].clamp(0, 1), target[y0:y1, x0:x1].clamp(0, 1)
    )
    loss = fg + 0.2 * outside + 0.3 * silhouette + args.ssim_weight * ssim_term
    if args.pose_opt:
        loss = loss + 0.01 * (
            (twists[:, :3] / 0.05).square().mean()
            + (twists[:, 3:] / (radius * 0.03)).square().mean()
        )
    if step % 100 == 0 and not torch.isfinite(loss):
        raise ValueError(f"Non-finite loss at step {step}")
    loss.backward()
    for opt in opts.values():
        opt.step()
        opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        params["scales"].clamp_(np.log(radius * 0.0003), np.log(radius * 0.03))
    if args.pose_opt:
        if step > 200:
            pose_optimizer.step()
        pose_optimizer.zero_grad(set_to_none=True)
    scheduler.step()
    strategy.step_post_backward(
        params, opts, state, step, info, lr=scheduler.get_last_lr()[0]
    )
    if step % 250 == 0 or step == args.steps - 1:
        print(
            f"{step}/{args.steps} loss={loss.item():.4f} fg={fg.item():.4f} "
            f"ssim={ssim_term.item():.3f} N={len(params['means'])} "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
    if (step + 1) % 500 == 0 or step + 1 == stop:
        torch.save(
            dict(
                step=step + 1,
                params=params.state_dict(),
                opts={k: opt.state_dict() for k, opt in opts.items()},
                scheduler=scheduler.state_dict(),
                twists=twists.detach(),
                pose_optimizer=pose_optimizer.state_dict(),
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
            ),
            checkpoint.with_suffix(".tmp"),
        )
        checkpoint.with_suffix(".tmp").replace(checkpoint)
    if step + 1 == stop:
        torch.save(
            {k: v.detach().cpu() for k, v in params.items()},
            args.out / f"params_{step}.pt",
        )
        with torch.no_grad():
            for j in range(0, len(ims), max(1, len(ims) // 8)):
                r, al, _ = rasterization(
                    means=params["means"],
                    quats=params["quats"],
                    scales=params["scales"].exp(),
                    opacities=params["opacities"].sigmoid(),
                    colors=torch.cat((params["sh0"], params["shN"]), 1),
                    viewmats=corrected_E(j),
                    Ks=K[j : j + 1],
                    width=W,
                    height=H,
                    sh_degree=min(step // 500, 3),
                    backgrounds=None,
                    packed=True,
                    near_plane=0.001,
                )
                Image.fromarray(
                    ((r[0] + 1 - al[0]).clamp(0, 1).cpu().numpy() * 255).astype("uint8")
                ).save(args.out / f"preview_{step}_{j:02d}.png")
            corrected = json.loads(json.dumps(data))
            for j, v in enumerate(corrected["views"]):
                v["c2w"] = torch.linalg.inv(corrected_E(j))[0].cpu().numpy().tolist()
            (args.out / "dataset.json").write_text(json.dumps(corrected, indent=2))

if start == args.steps:
    # The final checkpoint can precede the dataset export by a few seconds.
    with torch.no_grad():
        for j, v in enumerate(data["views"]):
            v["c2w"] = torch.linalg.inv(corrected_E(j))[0].cpu().numpy().tolist()
    (args.out / "dataset.json").write_text(json.dumps(data, indent=2))
    torch.save(
        {k: v.detach().cpu() for k, v in params.items()},
        args.out / f"params_{start - 1}.pt",
    )
if stop < args.steps:
    print(f"Paused at {stop}, use --resume to continue")
    raise SystemExit
export_splats(
    means=params["means"],
    scales=params["scales"],
    quats=params["quats"],
    opacities=params["opacities"],
    sh0=params["sh0"],
    shN=params["shN"],
    format="ply",
    save_to=str(args.out / "person.ply"),
)
print("Done", args.out, flush=True)
