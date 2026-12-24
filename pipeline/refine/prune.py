"""Prune Gaussians using multi-view foreground support."""

import cv2
import numpy as np
from PIL import Image


def prune(params, views):
    points = params["means"].numpy()
    hits = np.zeros(len(points), dtype=int)
    for v in views:
        m = (
            cv2.dilate(np.asarray(Image.open(v["mask"])), np.ones((9, 9), np.uint8))
            > 100
        )
        E = np.linalg.inv(v["c2w"])
        xyz = points @ E[:3, :3].T + E[:3, 3]
        uv = xyz @ np.array(v["K"]).T
        u, v = np.clip(uv[:, :2] / np.maximum(uv[:, 2:], 1e-8), -1e5, 1e5).astype(int).T
        h, w = m.shape
        ids = np.flatnonzero((xyz[:, 2] > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h))
        hits[ids] += m[v[ids], u[ids]]
    keep = (hits >= len(views) * 0.65) & (params["opacities"].sigmoid().numpy() > 0.04)
    if keep.sum() < 1000:
        raise ValueError("Too few Gaussians after pruning")
    return {k: v[keep].cuda() for k, v in params.items()}
