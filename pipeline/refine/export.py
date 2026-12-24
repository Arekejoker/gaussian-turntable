"""Export one ordinary static PLY and render the full orbit from its numbers."""

import shutil
import subprocess
import sys

import cv2 as cv
import numpy as np
import plyio as pk
import torch
from gsplat.exporter import export_splats
from prune import prune
from shared import (
    H,
    W,
    base,
    bgr,
    dest,
    hold,
    no,
    project,
    qa,
    raster,
    read,
    root,
    sha,
    t,
    training,
    write,
)
from validate import get_params, panel

cam_info = read(t / "scene/report.json")
focus = cam_info["focal_px"]
elev = cam_info["pitch"]
radius = focus / H
center = np.zeros(3)


def pose(yaw):
    return pk.camera(center, radius, yaw, elev)


def export(name):
    views = training()
    modelpath = dest / "model.ply"
    dest.mkdir(parents=True, exist_ok=True)
    inp = dict(
        training=sorted(map(no, base + read(t / "extra.json"))),
        hold=sorted(map(no, hold)),
    )
    assert sorted(map(no, views)) == inp["training"]
    if name.startswith("balanced/"):
        samples = read(root / (name + ".json"))
        assert set(map(int, samples["views"])) == set(inp["training"])
        assert min(samples["views"].values()) == samples["epochs"]
    cp = get_params(name)
    assert all(torch.isfinite(p).all() for p in cp.values())
    p = prune(cp, views)
    export_splats(**p, format="ply", save_to=str(modelpath))
    model = pk.params(modelpath)
    assert all(torch.equal(model[k], p[k]) for k in ["means", "quats"])
    assert model["sh_degree"] == 3
    meta = dict(
        center=center.tolist(),
        up=[0.0, -1.0, 0.0],
        capture_orbit=True,
        gaussians=len(p["means"]),
        views=[
            dict(
                c2w=pose(0).tolist(),
                K=pk.intr(1080, 1920, focus * 1920 / H * 0.87).tolist(),
                size=[1080, 1920],
                elevation=elev,
            )
        ],
    )
    write(dest / "jobs.json", meta)
    subprocess.run(
        [
            sys.executable,
            str(project / "tools/export_html.py"),
            "--model",
            str(modelpath),
            "--view",
            str(dest / "jobs.json"),
            "--output",
            str(dest / "viewer.html"),
        ],
        check=True,
    )
    stats = panel("final", model)
    info = dict(
        train_frames=inp["training"],
        held_out=inp["hold"],
        base_views=len(base),
        additional_views=len(views) - len(base),
        input_size=[W, H],
        sha256=sha(modelpath),
        **stats,
    )
    write(dest / "verification.json", info)
    shutil.copyfile(qa / "final-body.png", dest / "validation-views.png")
    print("PLY and viewer", modelpath, len(p["means"]))


def clip():
    model = pk.params(dest / "model.ply")
    width, height = 1080, 1920
    out = pk.enc(dest / "model-orbit.mp4", width, height)
    K = pk.intr(width, height, focus * height / H * 0.975)
    delta = []
    small = []
    clearances = []
    last = None
    for i in range(421):
        yaw = i * 360 / 420
        rgb, alpha = raster(model, np.linalg.inv(pose(yaw)), K, width, height)
        frame = bgr(rgb + (0.625 - 0.48) * (1 - alpha[..., None]))
        assert np.isfinite(frame).all()
        if i == 0:
            first = frame
        else:
            delta.append(float(cv.absdiff(last, frame).mean()))
        last = frame
        if i == 420:
            assert int(cv.absdiff(first, frame).max()) <= 1
            break
        if i % 35 == 0:
            small.append(cv.resize(frame, (234, 416), interpolation=cv.INTER_AREA))
        yy, xx = np.where(alpha.cpu().numpy() > 0.35)
        clearances.append(
            [
                int(xx.min()),
                int(yy.min()),
                int(width - 1 - xx.max()),
                int(height - 1 - yy.max()),
            ]
        )
        out.stdin.write(frame.tobytes())
    out.stdin.close()
    assert out.wait() == 0
    cv.imwrite(
        str(dest / "orbit.jpg"),
        np.vstack([np.hstack(small[i : i + 4]) for i in range(0, 12, 4)]),
        [cv.IMWRITE_JPEG_QUALITY, 95],
    )
    cap = cv.VideoCapture(str(dest / "model-orbit.mp4"))
    assert cap.isOpened() and cap.get(cv.CAP_PROP_FPS) == 60
    for i in range(420):
        ok, frame = cap.read()
        assert (
            ok and frame.shape == (height, width, 3) and np.ptp(frame[::12, ::12]) > 60
        )
    assert not cap.read()[0]
    cap.release()
    stats = dict(
        frames=420,
        width=width,
        height=height,
        fps=60,
        duration=7,
        delta_mean=float(np.mean(delta)),
        delta_peak=float(max(delta)),
        seam=delta[-1],
        margins_LTRB=np.min(clearances, axis=0).tolist(),
    )
    write(dest / "video-checks.json", stats)
    print(stats)


if __name__ == "__main__":
    with torch.no_grad():
        if sys.argv[1] == "video":
            clip()
        else:
            export("balanced/texture16")
