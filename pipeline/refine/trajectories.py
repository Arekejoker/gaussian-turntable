"""Track source features along the training arc only. Fit one 3D point per reliable track.
Saved coordinates pair canonical pinhole projections with unwarped video pixels.
"""

import cv2 as cv
import numpy as np
from shared import H, W, no, root, training

cv.setNumThreads(5)


def rays(P, xy, confidence):
    # P N,3,4. xy N,K,2. Each track has a different visibility mask.
    A = xy[:, :, :, None] * P[:, None, 2:3, :] - P[:, None, :2, :]
    M = A[:, :, :, :3]
    C = np.einsum("nkdj,nkdi->nkji", M, M)
    y = -np.einsum("nkdj,nkd->nkj", M, A[:, :, :, 3])
    weight = confidence.copy()
    for _ in range(4):
        lhs = (weight[:, :, None, None] * C).sum(0)
        rhs = (weight[:, :, None] * y).sum(0)
        point = np.linalg.solve(lhs + np.eye(3) * 0.0001, rhs[:, :, None])[..., 0]
        pix = point @ P[:, :, :3].transpose(0, 2, 1) + P[:, None, :, 3]
        proj = pix[:, :, :2] / pix[:, :, 2:]
        err = np.linalg.norm(proj - xy, axis=-1)
        weight = confidence / np.sqrt(1 + (err / 3.0) ** 2)
    return point, proj, err


def main():
    views = training()
    n = len(views)
    cams = np.array([np.array(v["K"]) @ np.linalg.inv(v["c2w"])[:3] for v in views])
    imgs = [cv.imread(v["image"], 0) for v in views]
    masks = [cv.imread(v["mask"], 0) for v in views]
    opts = dict(
        winSize=(19, 19),
        maxLevel=3,
        criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 20, 0.02),
    )
    results = [[] for v in views]
    for i in range(0, n, 2):
        m = cv.erode(np.uint8(masks[i] > 200), np.ones((7, 7), np.uint8))
        pts = cv.goodFeaturesToTrack(imgs[i], 1400, 0.00065, 5, mask=m, blockSize=4)[
            :, 0
        ]
        length = 19
        seq = [(i + j) % n for j in range(-length, length + 1)]
        xy = np.zeros((len(seq), len(pts), 2))
        vis = np.zeros(xy.shape[:2], float)
        xy[length] = pts
        vis[length] = 1
        for direction in (-1, 1):
            idx = np.arange(len(pts))
            x = pts.copy()
            for step in range(1, length + 1):
                r = length + step * direction
                k = seq[r - direction]
                l = seq[r]
                y, ok, err = cv.calcOpticalFlowPyrLK(imgs[k], imgs[l], x, None, **opts)
                rev, rk, _ = cv.calcOpticalFlowPyrLK(imgs[l], imgs[k], y, None, **opts)
                u, v = np.rint(y).astype(int).T
                fb = abs(x - rev).max(1)
                valid = (
                    (ok[:, 0] != 0)
                    & (rk[:, 0] != 0)
                    & (fb < 0.85)
                    & (err[:, 0] < 17)
                    & (masks[l][v.clip(0, H - 1), u.clip(0, W - 1)] > 150)
                )
                idx = idx[valid]
                x = y[valid]
                if not len(idx):
                    break
                xy[r, idx] = x
                vis[r, idx] = 1.0
        valid = vis.sum(0) >= 12
        vis = vis[:, valid]
        xy = xy[:, valid] + 0.5
        p, q, e = rays(cams[seq], xy, vis)
        avg = (e * vis).sum(0) / vis.sum(0)
        good = (avg < 4.7) & (np.abs(p[:, 2]) < 0.34) & (np.abs(p[:, 0]) < 0.34)
        for j, k in enumerate(seq):
            used = good & (vis[j] > 0.5) & (e[j] < 14.0)
            weight = (1 / (1 + (avg / 2.6) ** 2) * np.minimum(1, vis.sum(0) / 24))[
                used, None
            ]
            results[k].append(np.concatenate([q[j, used], xy[j, used], weight], 1))
        if i % 10 == 0:
            print(i, "tracked", len(pts), "reliable", good.sum(), flush=True)
    track = {str(no(v)): np.vstack(results[k]).astype("f") for k, v in enumerate(views)}
    print("lengths", np.percentile([len(w) for w in track.values()], [0, 50, 100]))
    np.savez_compressed(root / "tracks.npz", **track)


if __name__ == "__main__":
    main()
