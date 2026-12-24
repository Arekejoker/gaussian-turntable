"""All observations of the 3DGS come from a single H3 full-body sequence."""

import hashlib
import json
import os
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
import plyio as pk
import torch
from gsplat.rendering import rasterization
from torch.nn import functional as F

project = Path(__file__).resolve().parents[2]
root = Path(os.environ.get("GAUSSIAN_WORK", project / "work")).resolve() / "refine"
root.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(project / "pipeline"))
from polish import training_views  # noqa: E402

t = root.parent / "turntable"
dest = root.parent / "export"
torch.ones(1, device="cuda")
pre = root / "dense.ply"
initial = t / "dense"
H, W = 1792, 896
qa = root.parent / "qa"
qa.mkdir(exist_ok=True)
hold = pk.read(t / "scene/validation.json")["views"]
base = pk.read(t / "scene/dataset.json")["views"]
read = pk.read
T = pk.tensor
cv.setNumThreads(4)


def write(p, v):
    p.write_text(json.dumps(v, indent=2, ensure_ascii=False) + "\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def no(v):
    return int(Path(v["image"]).stem)


def training():
    v = training_views(initial, read(initial / "settings.json"))[0]
    assert len(v) == len({no(z) for z in v}) == 98
    assert set(no(z) for z in v).isdisjoint(no(z) for z in hold)
    assert all(
        Path(o["image"]).parent == root.parent / "frames"
        and Path(o["mask"]).parent == root.parent / "masks"
        for o in v
    )
    return sorted(v, key=no)


def raster(m, E, K, w, h):
    rgb, a, _ = rasterization(
        **m,
        viewmats=T(np.array(E)[None]),
        Ks=T(np.array(K)[None]),
        width=w,
        height=h,
        near_plane=0.001,
        far_plane=100.0,
        packed=True,
    )
    return (rgb[0] + 0.48 * (1 - a[0])).clamp(0, 1), a[0, :, :, 0]


def data(v):
    im = T(cv.imread(v["image"])[:, :, ::-1]) / 255
    a = T(cv.imread(v["mask"], 0)) / 255
    return im, a


def project_camera(v):
    return T(np.linalg.inv(v["c2w"])), T(v["K"])


def draw(p, E, K, w, h, grad=False, eps=0.30):
    rgb, alpha, meta = rasterization(
        means=p["means"],
        quats=p["quats"],
        scales=p["scales"].exp(),
        opacities=p["opacities"].sigmoid(),
        colors=torch.cat([p["sh0"], p["shN"]], 1),
        sh_degree=3,
        viewmats=E[None],
        Ks=K[None],
        width=w,
        height=h,
        near_plane=0.001,
        far_plane=100.0,
        packed=True,
        absgrad=grad,
        eps2d=eps,
    )
    return rgb[0], alpha[0], meta


def pre_params():
    # Read the exact unmodified pre-enhancement PLY; keep original opacity logits, rotation and scales.
    hdr, buf = pre.read_bytes().split(b"end_header\n", 1)
    cols = [
        s.split()[-1] for s in hdr.decode().splitlines() if s.startswith("property ")
    ]
    arr = np.frombuffer(buf, "<f4").reshape(-1, len(cols))
    p = pk.params(pre)
    return dict(
        means=p["means"],
        quats=p["quats"],
        scales=T(arr[:, [cols.index("scale_" + str(i)) for i in range(3)]]),
        opacities=T(arr[:, cols.index("opacity")].copy()),
        sh0=p["colors"][:, :1].contiguous(),
        shN=p["colors"][:, 1:].contiguous(),
    )


def grid(h, w):
    return torch.stack(
        torch.meshgrid(
            (torch.arange(w, device="cuda") + 0.5) * 2 / w - 1,
            (torch.arange(h, device="cuda") + 0.5) * 2 / h - 1,
            indexing="xy",
        ),
        -1,
    )


def resample(img, uv, mode="bilinear"):
    return F.grid_sample(img, uv, mode=mode, padding_mode="border", align_corners=False)


def size(x, dims):
    return F.interpolate(x, size=dims, mode="bilinear", align_corners=False)


def bgr(x):
    return (x.clamp(0, 1) * 255 + 0.5).byte().detach().cpu().numpy()[:, :, ::-1].copy()
