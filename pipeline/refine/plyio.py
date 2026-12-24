import json
import subprocess

import numpy as np
import torch

dev = "cuda"


def read(p):
    return json.loads(p.read_text())


def tensor(a):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)


def params(p):
    with open(p, "rb") as f:
        assert f.readline() == b"ply\n"
        names = []
        for line in iter(f.readline, b"end_header\n"):
            if not line:
                raise ValueError("Invalid PLY header")
            if line.startswith(b"element vertex "):
                n = int(line.split()[-1])
            if line.startswith(b"property "):
                names.append(line.decode().strip().split()[-1])
        A = np.fromfile(f, dtype="<f4").reshape(n, -1)
    assert len(names) == A.shape[1] and np.isfinite(A).all()
    v = lambda *keys: tensor(A[:, [names.index(k) for k in keys]])
    channels = lambda name: v(
        *sorted(
            [k for k in names if k.startswith(name)],
            key=lambda k: int(k.split("_")[-1]),
        )
    )
    sh0 = channels("f_dc_").reshape(n, 1, 3)
    rest = channels("f_rest_").reshape(n, 3, -1).transpose(1, 2)
    return {
        "means": v("x", "y", "z"),
        "quats": channels("rot_"),
        "scales": channels("scale_").exp(),
        "opacities": v("opacity")[:, 0].sigmoid().contiguous(),
        "colors": torch.cat((sh0, rest), 1),
        "sh_degree": int(np.sqrt(rest.shape[1] + 1)) - 1,
    }


def camera(center, radius, azim=0, elev=0):
    a, e = np.deg2rad([azim, elev])
    up = np.array([0.0, -1.0, 0.0])
    back = np.cos(e) * np.array([-np.sin(a), 0.0, -np.cos(a)]) + np.sin(e) * up
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    m = np.eye(4)
    m[:3] = np.stack(
        [right, np.cross(-back, right), -back, center + radius * back], axis=1
    )
    return m


def intr(w, h, f, xy=(0, 0)):
    return np.array([[f, 0, w / 2 + xy[0]], [0, f, h / 2 + xy[1]], [0, 0, 1]])


def enc(path, w, h):
    return subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            "60",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "5",
            "-preset",
            "fast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
