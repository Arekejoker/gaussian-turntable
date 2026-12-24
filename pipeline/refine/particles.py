"""Reassemble an exported 3DGS from world-space particles onto the first browser frame."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import plyio
import torch as T
import torch.nn.functional as F
from gsplat.rendering import rasterization
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path)
parser.add_argument("view", type=Path)
parser.add_argument("folder", type=Path)
args = parser.parse_args()
root = args.folder
jobs = plyio.read(args.view)
dev = plyio.dev
T.ones(1, device=dev)
model = plyio.params(args.model)
if len(model["means"]) != jobs["gaussians"] or model["sh_degree"] != 3:
    raise ValueError("Expected a matching degree-3 PLY and camera record")


def gpu(x):
    return T.as_tensor(x, dtype=T.float32, device=dev)


def sat(x):
    return x.clamp(0, 1) if T.is_tensor(x) else max(0, min(1, x))


def smooth(a, b, t):
    u = sat((t - a) / (b - a))
    return u * u * (3 - 2 * u)


def mix(a, b, f):
    return a + (b - a) * f


sin, cos, exp, pi = T.sin, T.cos, T.exp, math.pi
W, H = 1440, 1800
focal = jobs["views"][0]["K"][0][0] * H / jobs["views"][0]["size"][1]
K = gpu([[[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1]]])
cam = np.array(jobs["views"][0]["c2w"])
origin = np.array(jobs["center"])
basis = cam[:3, :3]
r = np.linalg.norm(cam[:3, 3] - origin)
P = model["means"]
SH = model["colors"].contiguous()
O = model["opacities"]
S = model["scales"]
Q = F.normalize(model["quats"], dim=1).contiguous()
N = len(P)
T.manual_seed(9281)


def noise():
    return T.rand(N, device=dev)


x, y, z = P.T
h = sat(y + 0.5)
phase = 2 * pi * noise()
a, b, c, d, e, g, j, k, m, n, o, q = [noise() for _ in range(12)]
kind = noise()
drift = (noise() - 0.5) * 0.12
hot = sat((noise() - 0.978) / 0.022) ** 2
giant = sat((noise() - 0.998) / 0.002) ** 2
# Helical streams mixed with local dust, all anchored to individual splat centers.
band = (a * 3).floor()
stream = 2 * pi * band / 3 + 13 * h + 0.8 * sin(h * 8.1) + 0.49 * (b - 0.5)
th = mix(stream, phase, smooth(0.69, 0.79, c))
rad = 0.20 + 0.29 * d**1.7
local = kind < 0.67
yawbias = sin(y * 10 + z * 14) * 0.14
dc = sat(SH[:, 0, :] * 0.28209479 + 0.5)
red = (
    smooth(0.06, 0.31, dc[:, 0] - dc[:, 1])
    * smooth(0.60, 0.50, h)
    * smooth(0.105, 0.20, h)
)
gold = smooth(0.18, 0.60, dc.mean(1))
blue = mix(gpu([0.075, 0.29, 0.68]), gpu([0.41, 0.86, 1.0]), e[:, None])
white = mix(gpu([1.0, 0.36, 0.09]), gpu([1.0, 0.91, 0.62]), e[:, None])
tint = mix(mix(blue, white, gold[:, None]), gpu([1.15, 0.085, 0.023]), red[:, None])
tint = mix(tint, gpu([1.0, 0.74, 0.39]), (hot * 0.75)[:, None])
# A narrow front advances from the face to the feet, with a late tail of sparks.
resolve = (
    0.375 + 0.405 * h + 0.015 * sin(x * 45 + y * 18) + 0.012 * sin(z * 93 + x * 33)
)
when = resolve + 0.085 * (j - 0.5)
tails = (g**10) * 0.20
arrival = (
    T.where(local, 0.102 + 0.19 * h + 0.16 * m, 0.30 + 0.32 * h + 0.19 * m) + tails
)
arrival = T.minimum(when + 0.115, arrival)
scatter = T.where(local, 0.004 + 0.19 * k**3.4, rad)
size = 0.00014 + 0.00037 * o**3 + 0.00070 * hot + 0.00215 * giant
identity = T.zeros_like(Q)
identity[:, 0] = 1.0
yi, xi = T.meshgrid(
    T.linspace(-1, 1, H, device=dev), T.linspace(-1, 1, W, device=dev), indexing="ij"
)
vign = exp(-2.4 * (xi**2 + 0.48 * yi**2))
night = (
    gpu([0.009, 0.015, 0.043])
    + vign[:, :, None] * gpu([0.023, 0.051, 0.094])
    + exp(-9 * ((xi + 0.28) ** 2 + (yi + 0.25) ** 2))[:, :, None]
    * gpu([0.065, 0.008, 0.005])
)
with Image.open(root / "frames/0000.png") as first:
    if first.size != (W, H):
        raise ValueError("The captured page must be 1440 x 1800")
    still = gpu(np.array(first.convert("RGB"))) / 255


def camera(t):
    u = 1 - smooth(-0.38, 0.80, t)
    ang = -1.13 * u
    ca, sa = math.cos(ang), math.sin(ang)
    R = basis @ np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]])
    C = np.eye(4)
    C[:3, :3] = R
    C[:3, 3] = origin - R[:, 2] * r * (1 - 0.113 * u) + np.array([0, -0.050 * u, 0])
    return gpu(np.linalg.inv(C)[None])


def positions(t):
    w = sat((arrival - t) / 0.52)
    delay = w * w * (1.6 - 0.6 * w)
    amp = delay * scatter + (1 - smooth(-0.10, 0.34, t)) * T.where(
        local, 0.28 * (0.06 + 0.94 * k**2), 0.018
    )
    theta = th + delay * 3.2 - t * 5.4 + yawbias
    yoff = T.where(
        local, (a - 0.5) * 1.65, 0.12 * sin(2 * theta + 6 * h) + 0.16 * (b - 0.5)
    )
    return P + T.stack(
        (amp * cos(theta), amp * yoff + delay * drift, amp * sin(theta)), 1
    )


def blur(x, step, sig):
    im = F.avg_pool2d(x.permute(2, 0, 1)[None], step, step)
    radius = math.ceil(sig * 2.5)
    axis = T.arange(-radius, radius + 1, device=dev)
    win = exp(-(axis**2) / (2 * sig * sig))
    win /= win.sum()
    w = win.expand(3, 1, 1, -1).contiguous()
    im = F.conv2d(im, w, padding=(0, radius), groups=3)
    im = F.conv2d(im, w.transpose(2, 3), padding=(radius, 0), groups=3)
    return F.interpolate(im, (H, W), mode="bilinear", align_corners=False)[0].permute(
        1, 2, 0
    )


def render(pts, sc, quat, opacity, col, E, degree=None):
    rgb, al, _ = rasterization(
        means=pts,
        quats=quat,
        scales=sc,
        opacities=opacity,
        colors=col,
        viewmats=E,
        Ks=K,
        width=W,
        height=H,
        sh_degree=degree,
        packed=True,
        near_plane=0.001,
    )
    return rgb[0], al[0]


@T.no_grad()
def draw(i):
    t = i / 120
    if i == 119:
        return still
    E = camera(t)
    xyz = positions(t)
    speed = sat((arrival - t) / 0.38)
    done = smooth(when - 0.035, when + 0.073, t)
    power = exp(-(((t - resolve) / 0.047) ** 2))
    glitter = 0.68 + 0.32 * sin(phase + t * (17 + 53 * q)) ** 4
    opacity = (0.10 + 0.78 * O) * (0.21 + 0.79 * n**3) * glitter
    opacity = opacity * (1 - smooth(when - 0.002, when + 0.110, t))
    weight = (0.29 + 1.18 * o**3 + hot * 6 + giant * 9) * (1 + power * 0.94)
    weight *= T.where(local, 0.78, 1.15)
    color = tint * weight[:, None]
    # Subframe integration for short light trails in motion.
    li = 0
    for dt, scale in [(0, 0.68), (-0.0017, 0.19), (-0.0034, 0.09), (-0.0051, 0.04)]:
        pos = xyz if dt == 0 else positions(t + dt)
        light, _ = render(
            pos,
            size[:, None].expand(-1, 3).contiguous(),
            identity,
            opacity.contiguous(),
            color,
            E,
        )
        li = li + scale * light
    # Accumulate the brighter moving splats along their actual orbital trajectories.
    if t < 0.77:
        keep = (o > 0.88) | (hot > 0.01)
        drag = opacity[keep] * smooth(0.05, 0.55, speed[keep])
        for u in range(1, 15):
            trace = positions(t - 0.00155 * u)[keep].contiguous()
            trail, _ = render(
                trace,
                (size[keep, None] * 0.74).expand(-1, 3).contiguous(),
                identity[keep],
                drag,
                color[keep],
                E,
            )
            li = li + trail * (1 - u / 15) ** 2 * 0.50
    rgb, alpha = render(P, S, Q, O * done, SH, E, 3)
    shroud = (
        night
        + gpu([0.04, 0.031, 0.016])
        * exp(-(((yi - 0.755) / 0.04) ** 2) - 9 * xi**2)[:, :, None]
    )
    bgFade = smooth(0.782, 0.996, t)
    # Reconstitute the recorded web page behind the now fully positioned splats.
    plate = rgb + (1 - alpha) * mix(shroud, still, bgFade)
    plate = mix(plate, still, smooth(0.84, 1.0, t))
    light = (
        li
        + 0.88 * blur(li, 3, 1.45)
        + 0.82 * blur(li, 9, 2.7)
        + 0.56 * blur(li, 24, 2.8)
    )
    return sat(plate + (1 - plate) * (1 - exp(-light * 0.87)))


(root / "intro").mkdir(exist_ok=True)
start = time.time()
for i in range(120):
    frame = draw(i)
    if not T.isfinite(frame).all():
        raise ValueError(f"Invalid render in frame {i}")
    A = (sat(frame) * 255 + 0.5).byte().cpu().numpy()
    Image.fromarray(A).save(root / "intro" / f"{i:04}.png", compress_level=1)
    if i % 10 == 0:
        print(i, round(time.time() - start, 1), flush=True)
